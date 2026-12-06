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
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <new>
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

static bool env_flag_enabled(const char* name) {
#ifdef _WIN32
    char buf[8] = {};
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    return (n == 1 && buf[0] == '1');
#else
    const char* v = getenv(name);
    return (v != nullptr && strcmp(v, "1") == 0);
#endif
}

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
    bool skip_value(int depth = 0) {
        if (depth > 64) return false; /* #282 P1-2: bound recursion depth on untrusted JSON */
        skip_ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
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
                            if (!cur.parse_u64(d) || d > static_cast<uint64_t>(INT32_MAX)) return false;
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
            /* #282 P1-2: wrap-free end bounds check against file_size - data_base_off */
            if (info.end < info.begin || info.end > file_size - data_base_off) return false;
            out_map.emplace(std::move(name), std::move(info));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) return false;
    }
    return true;
}

/* ---- Device Weight Structs (INT8, W4A8, W6A8, and native sm_120 NVFP4 W4A4!) ---- */
enum class QuantKind : uint8_t {
    kInt8  = 0,
    kW4A8  = 1,
    kW6A8  = 2,
    kNvfp4 = 3,
};

struct I8Linear {
    QuantKind kind = QuantKind::kInt8;
    int8_t* w = nullptr;        /* INT8 [N,K], W4A8/NVFP4 [N,K/2], or W6A8 [N,3K/4] */
    float* scale = nullptr;     /* F32 [N] (weight_scale / weight_s_channel; NULL for NVFP4) */
    uint8_t* s_rel = nullptr;   /* FP8 E4M3FN [N, K/16] (W4/W6) or 32x4x4 swizzled UE4M3 (NVFP4) */
    float* codebook = nullptr;  /* F32 [16] for W4A8 (NULL otherwise) */
    void* smooth_inv = nullptr; /* optional BF16 [K] SmoothQuant inverse scale for NVFP4 */
    float tscale = 1.0f;        /* F32 global tensor scale for NVFP4 */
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
    bool shared_in_nvfp4_smooth = false; /* true when qkv & mlp_in are both kNvfp4 w/ identical smooth_inv */
};

struct Flux2DoubleBlockW {
    I8Linear img_qkv, img_proj, img_mlp0, img_mlp2;
    I8Linear txt_qkv, txt_proj, txt_mlp0, txt_mlp2;
    void* img_q_norm = nullptr; /* BF16 [128] */
    void* img_k_norm = nullptr; /* BF16 [128] */
    void* txt_q_norm = nullptr; /* BF16 [128] */
    void* txt_k_norm = nullptr; /* BF16 [128] */
};

struct Flux2SingleBlockW {
    I8Linear lin1_qkv; /* Zero-copy row slice [0..3*H) of linear1 */
    I8Linear lin1_mlp; /* Zero-copy row slice [3*H..3*H+2*mlp_h) of linear1 */
    I8Linear lin2;     /* [H, H + mlp_h] */
    void* q_norm = nullptr;
    void* k_norm = nullptr;
};

static I8Linear slice_i8_rows(const I8Linear& base, int32_t row_off, int32_t out_rows) {
    I8Linear s = base;
    s.out_f = out_rows;
    s.scale = base.scale ? (base.scale + row_off) : nullptr;
    size_t ro = static_cast<size_t>(row_off);
    size_t k  = static_cast<size_t>(base.in_f);
    switch (base.kind) {
        case QuantKind::kInt8:
            s.w = base.w + ro * k;
            break;
        case QuantKind::kW4A8:
            s.w = base.w + ro * (k / 2u);
            s.s_rel = base.s_rel + ro * (k / 16u);
            break;
        case QuantKind::kW6A8:
            s.w = base.w + ro * ((k * 3u) / 4u);
            s.s_rel = base.s_rel + ro * (k / 16u);
            break;
        case QuantKind::kNvfp4:
            /* Caller validates (row_off & 127) == 0 && (k & 63) == 0 -> exact 128x4 (512-B) tile slice! */
            s.w = base.w + ro * (k / 2u);
            s.s_rel = base.s_rel + (ro / 128u) * (k / 64u) * 512u;
            break;
    }
    return s;
}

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

    int32_t arch = FDIT_ARCH_FLUX3;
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
    int32_t w4a8_count = 0;
    int32_t w6a8_count = 0;
    int32_t nvfp4_count = 0;
    int32_t bf16_count = 0;
    bool all_packed_fuseable = true;    /* #370 P2-2: tracked across every actual W4A8/W6A8 layer */
    size_t max_packed_unpack_bytes = 0; /* 0 for pure INT8/NVFP4; 54-96 MiB for W4A8/W6A8! */
    int8_t* d_w_unpack = nullptr;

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
    std::vector<Flux2DoubleBlockW> f2_double_blocks;
    std::vector<Flux2SingleBlockW> f2_single_blocks;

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
    void*    d_txt_in_cache = nullptr; /* BF16 [cap_txt, H] (FLUX.2 txt_in reuse cache) */
    void*    d_patch_tmp = nullptr; /* BF16 [cap_img, in_ch] */
    float*   d_pos_joint = nullptr; /* F32 [cap_tok, 4] */
    float*   d_pos_txt = nullptr;   /* F32 [cap_txt, 4] */
    int32_t* d_i32_acc = nullptr;   /* [chunk_rows, 2*mlp_h] — chunked so 3072^2 stays <= 512 MiB! */
    int32_t  acc_max_rows = 0;
    void*    d_sage_ws = nullptr;   /* Native INT8 SageAttention workspace */
    size_t   sage_ws_bytes = 0;
    uint8_t* d_nv_bs = nullptr;     /* NVFP4 swizzled activation UE4M3 block scales (~4 MiB) */
    float*   d_nv_ts = nullptr;     /* NVFP4 dynamic activation tensor scale [1] (on device!) */
    float*   d_nv_ab = nullptr;     /* NVFP4 cuBLASLt device alpha/beta [2] (zero host sync!) */

    /* Small fixed modulation scratch (~1 MiB); 3 separate d_temb slots avoid NonBlocking stream race (#282 P1-1)! */
    void* d_temb[3] = {nullptr, nullptr, nullptr}; /* BF16 [256] x 3 */
    __nv_bfloat16* h_temb_pinned[3] = {nullptr, nullptr, nullptr};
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
    int32_t attn_mode = FDIT_ATTN_SAGE_INT8;
    float   sol_tau = 0.50f;
    float   sparge_k_sim = 0.55f;
    bool    sol_keep_boundary = true;
    FditAttnCallback attn_cb = nullptr;
    void* attn_ctx = nullptr;

    double load_ms = 0.0;
    double last_forward_ms = 0.0;
    double last_txt_ms = 0.0;

    void free_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_xq); cf(d_xsc); cf(d_qkv); cf(d_mlp); cf(d_attn); cf(d_out);
        cf(d_x_joint); cf(d_img_tok); cf(d_txt_states); cf(d_txt_in_cache); cf(d_patch_tmp);
        cf(d_pos_joint); cf(d_pos_txt); cf(d_i32_acc); cf(d_sage_ws);
        cf(d_nv_bs); cf(d_nv_ts); cf(d_nv_ab);
        cap_tok = cap_txt = cap_img = acc_max_rows = 0;
        sage_ws_bytes = 0;
        scratch_bytes = 0;
        txt_cache_valid = false;
        cached_pos_h = cached_pos_w = cached_pos_t = 0;
    }

    bool ensure_scratch(int32_t n_img, int32_t n_txt) {
        int32_t n_tot = n_img + n_txt;
        if (n_tot <= cap_tok && n_img <= cap_img && n_txt <= cap_txt) return true;
        free_scratch();
        /* Fused IMMA INT8 GEMM needs 0 INT32 scratch for M>=256 (saves 288-558 MiB VRAM!!);
         * keep tiny 256-row fallback buffer (~18 MiB) strictly for small txt blocks (M<256). */
        int32_t acc_rows = (n_tot < 256) ? n_tot : 256;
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
        const size_t xq_cols = (arch == FDIT_ARCH_FLUX2)
            ? (static_cast<size_t>(H) + static_cast<size_t>(mlp_h))
            : static_cast<size_t>(mlp_h);
        const size_t xq_rows = (nvfp4_count > 0) ? (((s_tot + 15u) / 16u) * 16u) : s_tot;
        bool ok =
            alloc(&d_xq,        xq_rows * xq_cols) &&
            alloc(&d_xsc,       s_tot * sizeof(float)) &&
            alloc(&d_qkv,       s_tot * static_cast<size_t>(3 * H) * 2) &&
            alloc(&d_mlp,       s_tot * static_cast<size_t>(2 * mlp_h) * 2) &&
            alloc(&d_attn,      s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_out,       s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_x_joint,   s_tot * static_cast<size_t>(H) * 2) &&
            alloc(&d_img_tok,   s_img * static_cast<size_t>(H) * 2) &&
            alloc(&d_txt_states,s_txt * static_cast<size_t>(H) * 2) &&
            (arch != FDIT_ARCH_FLUX2 || alloc(&d_txt_in_cache, s_txt * static_cast<size_t>(H) * 2)) &&
            alloc(&d_patch_tmp, s_img * static_cast<size_t>(in_ch) * 2) &&
            alloc(&d_pos_joint, s_tot * 4 * sizeof(float)) &&
            alloc(&d_pos_txt,   s_txt * 4 * sizeof(float)) &&
            alloc(&d_i32_acc,   static_cast<size_t>(acc_rows) * static_cast<size_t>(2 * mlp_h) * sizeof(int32_t));
        size_t need_sage = fdit_sage_attn_workspace_bytes(n_tot, num_heads, 1);
        if (ok && need_sage > 0) {
            ok = alloc(&d_sage_ws, need_sage);
            if (ok) sage_ws_bytes = need_sage;
        }
        if (ok && nvfp4_count > 0) {
            size_t bs_bytes = fdit_nvfp4_bscale_bytes(n_tot, static_cast<int32_t>(xq_cols));
            ok = (bs_bytes > 0) &&
                 alloc(&d_nv_bs, bs_bytes) &&
                 alloc(&d_nv_ts, sizeof(float)) &&
                 alloc(&d_nv_ab, 2u * sizeof(float));
        }
        if (!ok) { free_scratch(); return false; }
        cap_tok = n_tot; cap_img = n_img; cap_txt = n_txt; acc_max_rows = acc_rows;
        scratch_bytes = tot + lt_ws_bytes + (d_w_unpack ? max_packed_unpack_bytes : 0u);
        return true;
    }

    /* Hybrid smart INT8 / W4A8 / W6A8 GEMM dispatch:
     *   - For small M <= 128 (grid_m == 1: txt_mode_blocks, FLUX.2 txt stream) OR when d_w_unpack
     *     is omitted (FDIT_LOW_VRAM=1 or tight-VRAM OOM fallback, saving 54-96 MiB!): run fused
     *     in-register fdit_w{4,6}a8_gemm_bf16 (1.5-1.7x faster at M<=128, zero DRAM unpack pass!).
     *   - For large M > 128 with d_w_unpack present: unpack ONCE per layer (~0.25 ms) then run
     *     3-stage fdit_int8_gemm_bf16 so grid_m CTAs share unpacked INT8 in L2 (~2x faster!). */
    cudaError_t run_nvfp4_gemm(
        const I8Linear& lin, const void* residual_bf16, void* out_bf16, int32_t M, cudaStream_t stream)
    {
        return fdit_nvfp4_gemm_bf16(
            lt, d_xq, lin.w, d_nv_bs, lin.s_rel, d_nv_ts, lin.tscale, d_nv_ab,
            residual_bf16, out_bf16, lt_ws, lt_ws_bytes, M, lin.out_f, lin.in_f, stream);
    }

    /* Quantize raw BF16 [M, K] (ConvRot INT8 or SmoothQuant NVFP4) + execute linear. */
    cudaError_t run_quant_linear_bf16(
        const void* x_bf16, const I8Linear& lin, const void* residual_bf16, void* out_bf16,
        int32_t M, cudaStream_t stream)
    {
        cudaError_t e;
        if (lin.kind == QuantKind::kNvfp4) {
            e = fdit_nvfp4_quant_bf16(x_bf16, lin.smooth_inv, d_xq, d_nv_bs, d_nv_ts, M, lin.in_f, stream);
            if (e != cudaSuccess) return e;
            return run_nvfp4_gemm(lin, residual_bf16, out_bf16, M, stream);
        }
        e = fdit_convrot_quant_i8_bf16(x_bf16, d_xq, d_xsc, M, lin.in_f, stream);
        if (e != cudaSuccess) return e;
        return run_i8_linear(d_xq, d_xsc, lin, residual_bf16, out_bf16, M, stream);
    }

    /* AdaLN -> quantize (ConvRot INT8 or SmoothQuant NVFP4 using dead tmp_bf16) + execute linear. */
    cudaError_t run_adaln_linear_bf16(
        const void* x_bf16, const void* scale_bf16, const void* shift_bf16,
        void* tmp_bf16, const I8Linear& lin, const void* residual_bf16, void* out_bf16,
        int32_t M, cudaStream_t stream)
    {
        cudaError_t e;
        if (lin.kind == QuantKind::kNvfp4) {
            e = fdit_adaln_bf16(x_bf16, scale_bf16, shift_bf16, tmp_bf16, M, lin.in_f, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            return run_quant_linear_bf16(tmp_bf16, lin, residual_bf16, out_bf16, M, stream);
        }
        e = fdit_adaln_convrot_quant_i8_bf16(x_bf16, scale_bf16, shift_bf16, d_xq, d_xsc, M, lin.in_f, 1e-6f, stream);
        if (e != cudaSuccess) return e;
        return run_i8_linear(d_xq, d_xsc, lin, residual_bf16, out_bf16, M, stream);
    }

    /* SwiGLU -> quantize (ConvRot INT8 or SmoothQuant NVFP4) + execute linear. */
    cudaError_t run_swiglu_linear_bf16(
        const void* gu_bf16, const I8Linear& lin, const void* residual_bf16, void* out_bf16,
        int32_t M, cudaStream_t stream)
    {
        cudaError_t e;
        if (lin.kind == QuantKind::kNvfp4) {
            e = fdit_swiglu_nvfp4_quant_bf16(gu_bf16, lin.smooth_inv, d_xq, d_nv_bs, d_nv_ts, M, lin.in_f, stream);
            if (e != cudaSuccess) return e;
            return run_nvfp4_gemm(lin, residual_bf16, out_bf16, M, stream);
        }
        e = fdit_swiglu_convrot_quant_i8_bf16(gu_bf16, d_xq, d_xsc, M, lin.in_f, stream);
        if (e != cudaSuccess) return e;
        return run_i8_linear(d_xq, d_xsc, lin, residual_bf16, out_bf16, M, stream);
    }

    cudaError_t run_i8_linear(
        const int8_t* qx, const float* sx, const I8Linear& lin,
        const void* residual_bf16, void* out_bf16, int32_t M, cudaStream_t stream)
    {
        const bool aligned_fused = ((lin.out_f & 127) == 0) && ((lin.in_f & 63) == 0) &&
            ((reinterpret_cast<uintptr_t>(qx) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(lin.w) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(lin.scale) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
            (residual_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(residual_bf16) & 15u) == 0u));
        const bool prefer_fused_w4 = (M <= 256) || (d_w_unpack == nullptr);
        const bool prefer_fused_w6 = (M <= 128) || (d_w_unpack == nullptr);
        if (aligned_fused) {
            if (lin.kind == QuantKind::kW4A8 && prefer_fused_w4) {
                return fdit_w4a8_gemm_bf16(
                    qx, lin.w, lin.s_rel, lin.codebook, sx, lin.scale, residual_bf16, out_bf16,
                    M, lin.out_f, lin.in_f, stream);
            }
            if (lin.kind == QuantKind::kW6A8 && prefer_fused_w6) {
                return fdit_w6a8_gemm_bf16(
                    qx, lin.w, lin.s_rel, sx, lin.scale, residual_bf16, out_bf16,
                    M, lin.out_f, lin.in_f, stream);
            }
        }
        const int8_t* w_eff = lin.w;
        if (lin.kind == QuantKind::kW4A8) {
            if (!d_w_unpack) return cudaErrorInvalidValue;
            cudaError_t eu = fdit_unpack_w4a8_to_i8(lin.w, lin.s_rel, lin.codebook, d_w_unpack, lin.out_f, lin.in_f, stream);
            if (eu != cudaSuccess) return eu;
            w_eff = d_w_unpack;
        } else if (lin.kind == QuantKind::kW6A8) {
            if (!d_w_unpack) return cudaErrorInvalidValue;
            cudaError_t eu = fdit_unpack_w6a8_to_i8(lin.w, lin.s_rel, d_w_unpack, lin.out_f, lin.in_f, stream);
            if (eu != cudaSuccess) return eu;
            w_eff = d_w_unpack;
        }
        /* Large aligned GEMMs run single-shot via fused-epilogue IMMA kernel (zero INT32 scratch!). */
        if (M >= 256 && (lin.out_f & 127) == 0 && (lin.in_f & 63) == 0) {
            return fdit_int8_gemm_bf16(
                lt, qx, w_eff, sx, lin.scale, residual_bf16, out_bf16,
                nullptr, lt_ws, lt_ws_bytes, M, lin.out_f, lin.in_f, stream);
        }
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
                lt, qx_p, w_eff, sx_p, lin.scale, res_p, out_p,
                d_i32_acc, lt_ws, lt_ws_bytes, chunk, lin.out_f, lin.in_f, stream);
            if (e != cudaSuccess) return e;
            row0 += chunk;
        }
        return cudaSuccess;
    }

    cudaError_t run_attn(const void* qkv_bf16, void* out_bf16, int32_t M, bool is_boundary_block, cudaStream_t stream) {
        if (attn_cb) {
            return attn_cb(qkv_bf16, out_bf16, M, num_heads, stream, attn_ctx);
        }
        if (attn_mode == FDIT_ATTN_BF16_FA2) {
            return fdit_flash_attn_qkv_bf16(qkv_bf16, out_bf16, M, num_heads, stream);
        }
        if (attn_mode == FDIT_ATTN_SAGE_INT8_SPARGE && !(sol_keep_boundary && is_boundary_block)) {
            return fdit_sage_attn_qkv_sparge_bf16(
                qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, sol_tau, sparge_k_sim, stream);
        }
        int32_t use_sol = (attn_mode == FDIT_ATTN_SAGE_INT8_SOL && !(sol_keep_boundary && is_boundary_block)) ? 1 : 0;
        return fdit_sage_attn_qkv_bf16(qkv_bf16, out_bf16, d_sage_ws, sage_ws_bytes, M, num_heads, use_sol, sol_tau, stream);
    }

    /* FLUX.2 DoubleStreamBlock ([txt, img] joint attention, theta=2000, SwiGLU, global modulations). */
    cudaError_t run_f2_double_block(
        const Flux2DoubleBlockW& blk, int32_t n_txt, int32_t n_img, bool is_boundary_block, cudaStream_t stream)
    {
        constexpr float kQkEps = 1.1920929e-7f; /* torch.finfo(torch.float32).eps (layers.py:119) */
        constexpr float kTheta = 2000.0f;
        const int32_t n_tot = n_txt + n_img;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const uint8_t* im = static_cast<const uint8_t*>(d_mod_ei); /* [6*H]: sft1,scl1,gt1,sft2,scl2,gt2 */
        const uint8_t* tm = static_cast<const uint8_t*>(d_mod_et);
        uint8_t* qkv_img = static_cast<uint8_t*>(d_qkv) + static_cast<size_t>(n_txt) * (3u * hb);
        const uint8_t* attn_img = static_cast<const uint8_t*>(d_attn) + static_cast<size_t>(n_txt) * hb;
        cudaError_t e;

        /* 1. txt_qkv -> d_qkv[0..n_txt), img_qkv -> d_qkv[n_txt..n_tot) (d_out is dead!) */
        e = run_adaln_linear_bf16(d_txt_states, tm + hb, tm, d_out, blk.txt_qkv, nullptr, d_qkv, n_txt, stream);
        if (e != cudaSuccess) return e;
        e = run_adaln_linear_bf16(d_img_tok, im + hb, im, d_out, blk.img_qkv, nullptr, qkv_img, n_img, stream);
        if (e != cudaSuccess) return e;

        /* 2. Per-stream QKNorm + 4-axis RoPE (theta=2000) */
        e = fdit_qknorm_rope_4d_qkv_bf16(d_qkv, blk.txt_q_norm, blk.txt_k_norm, d_pos_joint, n_txt, num_heads, kQkEps, kTheta, stream);
        if (e != cudaSuccess) return e;
        e = fdit_qknorm_rope_4d_qkv_bf16(qkv_img, blk.img_q_norm, blk.img_k_norm, d_pos_joint + static_cast<size_t>(n_txt) * 4u, n_img, num_heads, kQkEps, kTheta, stream);
        if (e != cudaSuccess) return e;

        /* 3. Joint [txt, img] attention */
        e = run_attn(d_qkv, d_attn, n_tot, is_boundary_block, stream);
        if (e != cudaSuccess) return e;

        /* 4. Image proj + MLP (SwiGLU) */
        e = run_quant_linear_bf16(attn_img, blk.img_proj, nullptr, d_out, n_img, stream);
        if (e != cudaSuccess) return e;
        e = fdit_gated_residual_add_bf16(d_img_tok, d_out, im + 2u * hb, n_img, H, stream);
        if (e != cudaSuccess) return e;
        e = run_adaln_linear_bf16(d_img_tok, im + 4u * hb, im + 3u * hb, d_out, blk.img_mlp0, nullptr, d_mlp, n_img, stream);
        if (e != cudaSuccess) return e;
        e = run_swiglu_linear_bf16(d_mlp, blk.img_mlp2, nullptr, d_out, n_img, stream);
        if (e != cudaSuccess) return e;
        e = fdit_gated_residual_add_bf16(d_img_tok, d_out, im + 5u * hb, n_img, H, stream);
        if (e != cudaSuccess) return e;

        /* 5. Text proj + MLP (SwiGLU) */
        e = run_quant_linear_bf16(d_attn, blk.txt_proj, nullptr, d_out, n_txt, stream);
        if (e != cudaSuccess) return e;
        e = fdit_gated_residual_add_bf16(d_txt_states, d_out, tm + 2u * hb, n_txt, H, stream);
        if (e != cudaSuccess) return e;
        e = run_adaln_linear_bf16(d_txt_states, tm + 4u * hb, tm + 3u * hb, d_out, blk.txt_mlp0, nullptr, d_mlp, n_txt, stream);
        if (e != cudaSuccess) return e;
        e = run_swiglu_linear_bf16(d_mlp, blk.txt_mlp2, nullptr, d_out, n_txt, stream);
        if (e != cudaSuccess) return e;
        return fdit_gated_residual_add_bf16(d_txt_states, d_out, tm + 5u * hb, n_txt, H, stream);
    }

    /* FLUX.2 SingleStreamBlock (zero-copy linear1 slicing + fused concat+SwiGLU INT8/NVFP4!). */
    cudaError_t run_f2_single_block(
        const Flux2SingleBlockW& blk, int32_t n_tot, bool is_boundary_block, cudaStream_t stream)
    {
        constexpr float kQkEps = 1.1920929e-7f;
        constexpr float kTheta = 2000.0f;
        const size_t hb = static_cast<size_t>(H) * 2u;
        const uint8_t* sm = static_cast<const uint8_t*>(d_mod_si); /* [3*H]: shift, scale, gate */
        cudaError_t e;

        if (blk.lin1_qkv.kind == QuantKind::kNvfp4) {
            /* lin1_qkv & lin1_mlp are sliced from the same linear1 -> share 1x quant! (d_out is dead!) */
            e = fdit_adaln_bf16(d_x_joint, sm + hb, sm, d_out, n_tot, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = fdit_nvfp4_quant_bf16(d_out, blk.lin1_qkv.smooth_inv, d_xq, d_nv_bs, d_nv_ts, n_tot, H, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.lin1_qkv, nullptr, d_qkv, n_tot, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.lin1_mlp, nullptr, d_mlp, n_tot, stream);
            if (e != cudaSuccess) return e;
        } else {
            e = fdit_adaln_convrot_quant_i8_bf16(d_x_joint, sm + hb, sm, d_xq, d_xsc, n_tot, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.lin1_qkv, nullptr, d_qkv, n_tot, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.lin1_mlp, nullptr, d_mlp, n_tot, stream);
            if (e != cudaSuccess) return e;
        }
        e = fdit_qknorm_rope_4d_qkv_bf16(d_qkv, blk.q_norm, blk.k_norm, d_pos_joint, n_tot, num_heads, kQkEps, kTheta, stream);
        if (e != cudaSuccess) return e;
        e = run_attn(d_qkv, d_attn, n_tot, is_boundary_block, stream);
        if (e != cudaSuccess) return e;
        if (blk.lin2.kind == QuantKind::kNvfp4) {
            e = fdit_concat_swiglu_nvfp4_quant_bf16(d_attn, d_mlp, blk.lin2.smooth_inv, d_xq, d_nv_bs, d_nv_ts, n_tot, H, mlp_h, stream);
            if (e != cudaSuccess) return e;
            e = run_nvfp4_gemm(blk.lin2, nullptr, d_out, n_tot, stream);
            if (e != cudaSuccess) return e;
        } else {
            e = fdit_concat_swiglu_convrot_quant_i8_bf16(d_attn, d_mlp, d_xq, d_xsc, n_tot, H, mlp_h, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.lin2, nullptr, d_out, n_tot, stream);
            if (e != cudaSuccess) return e;
        }
        return fdit_gated_residual_add_bf16(d_x_joint, d_out, sm + 2u * hb, n_tot, H, stream);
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
        bool is_boundary_block,
        cudaStream_t stream)
    {
        const size_t h_bytes = static_cast<size_t>(H) * 2;
        const uint8_t* m0 = static_cast<const uint8_t*>(mod0_bf16);
        const void* shift0 = m0;
        const void* scale0 = m0 + h_bytes;
        const void* gate0  = m0 + 2 * h_bytes;

        /* 1-2. AdaLN + shared quant + parallel qkv & mlp_in (supports INT8/W4/W6 and native sm_120 NVFP4!). */
        cudaError_t e = cudaSuccess;
        const bool qkv_fp4 = (blk.qkv.kind == QuantKind::kNvfp4);
        const bool mlp_fp4 = (blk.mlp_in.kind == QuantKind::kNvfp4);
        if (!qkv_fp4 && !mlp_fp4) {
            e = fdit_adaln_convrot_quant_i8_bf16(x_bf16, scale0, shift0, d_xq, d_xsc, span0_len, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            if (mod1_bf16 && span0_len < M) {
                const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                e = fdit_adaln_convrot_quant_i8_bf16(
                    static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                    m1 + h_bytes, m1, d_xq + static_cast<int64_t>(span0_len) * H,
                    d_xsc + span0_len, M - span0_len, H, 1e-6f, stream);
                if (e != cudaSuccess) return e;
            }
            e = run_i8_linear(d_xq, d_xsc, blk.qkv, nullptr, d_qkv, M, stream);
            if (e != cudaSuccess) return e;
            e = run_i8_linear(d_xq, d_xsc, blk.mlp_in, nullptr, d_mlp, M, stream);
            if (e != cudaSuccess) return e;
        } else {
            /* d_out [M, H] is 100% dead at start of block -> zero extra VRAM for AdaLN output! */
            e = fdit_adaln_bf16(x_bf16, scale0, shift0, d_out, span0_len, H, 1e-6f, stream);
            if (e != cudaSuccess) return e;
            if (mod1_bf16 && span0_len < M) {
                const uint8_t* m1 = static_cast<const uint8_t*>(mod1_bf16);
                e = fdit_adaln_bf16(
                    static_cast<const uint8_t*>(x_bf16) + static_cast<int64_t>(span0_len) * h_bytes,
                    m1 + h_bytes, m1,
                    static_cast<uint8_t*>(d_out) + static_cast<int64_t>(span0_len) * h_bytes,
                    M - span0_len, H, 1e-6f, stream);
                if (e != cudaSuccess) return e;
            }
            if (qkv_fp4 && mlp_fp4 && blk.shared_in_nvfp4_smooth) {
                /* Joint SmoothQuant scale -> 1x NVFP4 quant shared by BOTH qkv AND mlp_in! */
                e = fdit_nvfp4_quant_bf16(d_out, blk.qkv.smooth_inv, d_xq, d_nv_bs, d_nv_ts, M, H, stream);
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.qkv, nullptr, d_qkv, M, stream);
                if (e != cudaSuccess) return e;
                e = run_nvfp4_gemm(blk.mlp_in, nullptr, d_mlp, M, stream);
                if (e != cudaSuccess) return e;
            } else {
                e = run_quant_linear_bf16(d_out, blk.qkv, nullptr, d_qkv, M, stream);
                if (e != cudaSuccess) return e;
                e = run_quant_linear_bf16(d_out, blk.mlp_in, nullptr, d_mlp, M, stream);
                if (e != cudaSuccess) return e;
            }
        }

        /* 3. Fused QKNorm + 4-axis RoPE in-place on qkv */
        e = fdit_qknorm_rope_4d_qkv_bf16(
            d_qkv, blk.q_norm_scale, blk.k_norm_scale, pos4_d, M, num_heads, 1e-6f, 10000.0f, stream);
        if (e != cudaSuccess) return e;

        /* 4. Native INT8 SageAttention (default), optional Sol-Attn block skip, BF16 FA2, or callback! */
        e = run_attn(d_qkv, d_attn, M, is_boundary_block, stream);
        if (e != cudaSuccess) return e;

        /* 5. attn_out -> d_out */
        e = run_quant_linear_bf16(d_attn, blk.attn_out, nullptr, d_out, M, stream);
        if (e != cudaSuccess) return e;

        /* 6. mlp_out: Fused SwiGLU+Quant -> GEMM + fused in-place residual (+ d_out) */
        e = run_swiglu_linear_bf16(d_mlp, blk.mlp_out, d_out, d_out, M, stream);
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

    cudaError_t embed_time(int slot, float t, const Bf16Linear& l0, const Bf16Linear& l1, void* vec_out, cudaStream_t stream) {
        build_timestep_emb_bf16(t, h_temb_pinned[slot]);
        cudaError_t e = cudaMemcpyAsync(d_temb[slot], h_temb_pinned[slot], 256 * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        e = fdit_bf16_gemm_bf16(lt, d_temb[slot], l0.w, d_vec_tmp, lt_ws, lt_ws_bytes, 1, l0.out_f, l0.in_f, stream);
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
        for (int i = 0; i < 3; ++i) {
            cf(d_temb[i]);
            if (h_temb_pinned[i]) { cudaFreeHost(h_temb_pinned[i]); h_temb_pinned[i] = nullptr; }
        }
        cf(d_w_unpack);
        cf(d_vec_tmp); cf(d_vec_img); cf(d_vec_zero); cf(d_vec_tgt);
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

    FditFlux3Engine* eng = nullptr;
    try {
        auto t0 = std::chrono::steady_clock::now();
        MappedFile mf;
        if (!mf.open_ro(safetensors_path)) return -2;

        uint64_t data_base = 0;
        std::unordered_map<std::string, StTensorInfo> hdr;
        if (!parse_safetensors_header(mf.data, mf.size, data_base, hdr)) return -3;

        eng = new (std::nothrow) FditFlux3Engine();
        if (!eng) return -4;
        if (cublasLtCreate(&eng->lt) != CUBLAS_STATUS_SUCCESS) { delete eng; return -4; }
        if (cudaMalloc(&eng->lt_ws, eng->lt_ws_bytes) != cudaSuccess) { delete eng; return -5; }

        auto valid_dim = [](int64_t d, int64_t max_d = 1LL << 20) -> bool {
            return d > 0 && d <= max_d;
        };

        auto load_bf16 = [&](const std::string& key, Bf16Linear& dst,
                             int32_t exp_out = -1, int32_t exp_in = -1) -> bool {
            auto it = hdr.find(key);
            if (it == hdr.end() || it->second.dtype != "BF16" || it->second.shape.size() != 2) return false;
            int64_t s0 = it->second.shape[0], s1 = it->second.shape[1];
            if (!valid_dim(s0) || !valid_dim(s1)) return false;
            dst.out_f = static_cast<int32_t>(s0);
            dst.in_f  = static_cast<int32_t>(s1);
            if ((exp_out > 0 && dst.out_f != exp_out) || (exp_in > 0 && dst.in_f != exp_in)) return false;
            uint64_t nb = it->second.end - it->second.begin;
            uint64_t exp_nb = static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1) * 2ULL;
            if (nb != exp_nb) return false;
            if (!upload_bytes(mf.data + data_base + it->second.begin, static_cast<size_t>(nb),
                              &dst.w, eng->weight_allocs, eng->weights_bytes))
                return false;
            eng->bf16_count++;
            return true;
        };

        auto load_vec_bf16 = [&](const std::string& key, int32_t expected_len, void** dst) -> bool {
            auto it = hdr.find(key);
            if (it == hdr.end() || it->second.dtype != "BF16") return false;
            uint64_t nb = it->second.end - it->second.begin;
            if (nb != static_cast<uint64_t>(expected_len) * 2ULL) return false;
            return upload_bytes(mf.data + data_base + it->second.begin, static_cast<size_t>(nb),
                                dst, eng->weight_allocs, eng->weights_bytes);
        };

        bool nvfp4_unsupported = false;
        auto load_i8 = [&](const std::string& stem, I8Linear& dst,
                           int32_t exp_out = -1, int32_t exp_in = -1,
                           bool track_unpack = true) -> bool {
            /* Check native sm_120 NVFP4 (W4A4 E2M1 + swizzled UE4M3 g16 + optional SmoothQuant) first! */
            auto iq4 = hdr.find(stem + ".qdata_nvfp4");
            if (iq4 != hdr.end()) {
                if (fdit_nvfp4_is_supported() == 0) { nvfp4_unsupported = true; return false; }
                auto ibs = hdr.find(stem + ".bscale_nvfp4");
                auto its = hdr.find(stem + ".tscale_nvfp4");
                if (ibs == hdr.end() || its == hdr.end()) return false;
                if (iq4->second.dtype != "U8" || (ibs->second.dtype != "U8" && ibs->second.dtype != "F8_E4M3") ||
                    its->second.dtype != "F32") return false;
                if (iq4->second.shape.size() != 2) return false;
                int64_t s0 = iq4->second.shape[0], s1 = iq4->second.shape[1];
                if (!valid_dim(s0) || !valid_dim(s1) || (s0 & 15) != 0) return false;
                int64_t in_f64 = s1 * 2LL;
                if (!valid_dim(in_f64) || (in_f64 & 63) != 0) return false;
                const int32_t out_f = static_cast<int32_t>(s0);
                const int32_t in_f  = static_cast<int32_t>(in_f64);
                if (exp_out > 0 && out_f != exp_out) return false;
                if (exp_in > 0 && in_f != exp_in) return false;
                size_t exp_bs = fdit_nvfp4_bscale_bytes(out_f, in_f);
                if (exp_bs == 0u) return false;
                uint64_t nbq = iq4->second.end - iq4->second.begin;
                uint64_t nbb = ibs->second.end - ibs->second.begin;
                uint64_t nbt = its->second.end - its->second.begin;
                if (nbq != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
                if (nbb != static_cast<uint64_t>(exp_bs)) return false;
                if (nbt != sizeof(float)) return false;
                float ts_val = 0.0f;
                memcpy(&ts_val, mf.data + data_base + its->second.begin, sizeof(float));
                if (!isfinite(ts_val) || ts_val < 0.0f) return false;

                void *dw = nullptr, *dbs = nullptr, *dsm = nullptr;
                if (!upload_bytes(mf.data + data_base + iq4->second.begin, static_cast<size_t>(nbq),
                                  &dw, eng->weight_allocs, eng->weights_bytes)) return false;
                if (!upload_bytes(mf.data + data_base + ibs->second.begin, static_cast<size_t>(nbb),
                                  &dbs, eng->weight_allocs, eng->weights_bytes)) return false;
                auto ism = hdr.find(stem + ".smooth_inv");
                if (ism != hdr.end()) {
                    if (ism->second.dtype != "BF16") return false;
                    uint64_t nbsm = ism->second.end - ism->second.begin;
                    if (nbsm != static_cast<uint64_t>(in_f) * 2ULL) return false;
                    if (!upload_bytes(mf.data + data_base + ism->second.begin, static_cast<size_t>(nbsm),
                                      &dsm, eng->weight_allocs, eng->weights_bytes)) return false;
                }
                dst.kind = QuantKind::kNvfp4;
                dst.w = static_cast<int8_t*>(dw);
                dst.s_rel = static_cast<uint8_t*>(dbs);
                dst.scale = nullptr;
                dst.codebook = nullptr;
                dst.smooth_inv = dsm;
                dst.tscale = ts_val;
                dst.out_f = out_f;
                dst.in_f = in_f;
                eng->nvfp4_count++;
                return true;
            }

            auto iw = hdr.find(stem + ".weight");
            if (iw == hdr.end() || iw->second.shape.size() != 2) return false;
            int64_t s0 = iw->second.shape[0], s1 = iw->second.shape[1];
            if (!valid_dim(s0) || !valid_dim(s1)) return false;
            const int32_t out_f = static_cast<int32_t>(s0);
            if (exp_out > 0 && out_f != exp_out) return false;

            auto is_rel = hdr.find(stem + ".weight_s_rel");
            auto is_ch  = hdr.find(stem + ".weight_s_channel");
            if (is_rel != hdr.end() && is_ch != hdr.end()) {
                /* Packed grouped W4A8 (4-bit Lloyd-Max) or W6A8 (6-bit uniform) with FP8 E4M3FN group-16 scales */
                if (iw->second.dtype != "I8" && iw->second.dtype != "U8") return false;
                if (is_rel->second.dtype != "U8" && is_rel->second.dtype != "F8_E4M3") return false;
                if (is_ch->second.dtype != "F32" || is_rel->second.shape.size() != 2) return false;
                int64_t sr0 = is_rel->second.shape[0], sr1 = is_rel->second.shape[1];
                if (sr0 != s0 || !valid_dim(sr1, (1LL << 20) / 16)) return false;
                int64_t in_f64 = sr1 * 16LL;
                if (!valid_dim(in_f64) || (in_f64 % 256) != 0) return false;
                const int32_t in_f = static_cast<int32_t>(in_f64);
                if (exp_in > 0 && in_f != exp_in) return false;

                QuantKind qk;
                if (s1 * 2LL == in_f64) {
                    qk = QuantKind::kW4A8;
                } else if (s1 * 4LL == in_f64 * 3LL) {
                    qk = QuantKind::kW6A8;
                } else {
                    return false;
                }
                uint64_t nbw = iw->second.end - iw->second.begin;
                uint64_t nbr = is_rel->second.end - is_rel->second.begin;
                uint64_t nbc = is_ch->second.end - is_ch->second.begin;
                if (nbw != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
                if (nbr != static_cast<uint64_t>(sr0) * static_cast<uint64_t>(sr1)) return false;
                if (nbc != static_cast<uint64_t>(out_f) * sizeof(float)) return false;

                void *dw = nullptr, *dr = nullptr, *dc = nullptr, *dcb = nullptr;
                if (!upload_bytes(mf.data + data_base + iw->second.begin, static_cast<size_t>(nbw),
                                  &dw, eng->weight_allocs, eng->weights_bytes)) return false;
                if (!upload_bytes(mf.data + data_base + is_rel->second.begin, static_cast<size_t>(nbr),
                                  &dr, eng->weight_allocs, eng->weights_bytes)) return false;
                if (!upload_bytes(mf.data + data_base + is_ch->second.begin, static_cast<size_t>(nbc),
                                  &dc, eng->weight_allocs, eng->weights_bytes)) return false;

                if (qk == QuantKind::kW4A8) {
                    auto icb = hdr.find(stem + ".weight_codebook");
                    if (icb != hdr.end()) {
                        if (icb->second.dtype != "F32") return false;
                        uint64_t nbcb = icb->second.end - icb->second.begin;
                        if (nbcb != 16ULL * sizeof(float)) return false;
                        if (!upload_bytes(mf.data + data_base + icb->second.begin, static_cast<size_t>(nbcb),
                                          &dcb, eng->weight_allocs, eng->weights_bytes)) return false;
                    }
                    eng->w4a8_count++;
                } else {
                    eng->w6a8_count++;
                }

                dst.kind = qk;
                dst.w = static_cast<int8_t*>(dw);
                dst.s_rel = static_cast<uint8_t*>(dr);
                dst.scale = static_cast<float*>(dc);
                dst.codebook = static_cast<float*>(dcb);
                dst.out_f = out_f;
                dst.in_f = in_f;
                if ((out_f & 127) != 0 || (in_f & 63) != 0) eng->all_packed_fuseable = false;
                if (track_unpack) {
                    size_t need_unpack = static_cast<size_t>(out_f) * static_cast<size_t>(in_f);
                    if (need_unpack > eng->max_packed_unpack_bytes) eng->max_packed_unpack_bytes = need_unpack;
                }
                return true;
            }

            /* Standard ConvRot INT8 per-row scaled linear */
            auto is = hdr.find(stem + ".weight_scale");
            if (is == hdr.end() || iw->second.dtype != "I8" || is->second.dtype != "F32") return false;
            if ((s1 % 256) != 0) return false;
            const int32_t in_f = static_cast<int32_t>(s1);
            if (exp_in > 0 && in_f != exp_in) return false;
            uint64_t nbw = iw->second.end - iw->second.begin;
            uint64_t nbs = is->second.end - is->second.begin;
            if (nbw != static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1)) return false;
            if (nbs != static_cast<uint64_t>(out_f) * sizeof(float)) return false;
            void *dw = nullptr, *ds = nullptr;
            if (!upload_bytes(mf.data + data_base + iw->second.begin, static_cast<size_t>(nbw),
                              &dw, eng->weight_allocs, eng->weights_bytes))
                return false;
            if (!upload_bytes(mf.data + data_base + is->second.begin, static_cast<size_t>(nbs),
                              &ds, eng->weight_allocs, eng->weights_bytes))
                return false;
            dst.kind = QuantKind::kInt8;
            dst.w = static_cast<int8_t*>(dw);
            dst.scale = static_cast<float*>(ds);
            dst.s_rel = nullptr;
            dst.codebook = nullptr;
            dst.out_f = out_f;
            dst.in_f = in_f;
            eng->i8_count++;
            return true;
        };

        const bool is_flux2 = (hdr.find("double_stream_modulation_img.lin.weight") != hdr.end());
        if (is_flux2) {
            eng->arch = FDIT_ARCH_FLUX2;
            if (!load_bf16("img_in.weight", eng->emb_in_img)) { delete eng; return -6; }
            eng->H = eng->emb_in_img.out_f;
            eng->in_ch = eng->emb_in_img.in_f;
            if (eng->H <= 0 || (eng->H % 256) != 0 || eng->H > 65536 || eng->in_ch <= 0 || eng->in_ch > 4096) {
                delete eng; return -6;
            }
            eng->num_heads = eng->H / 128;

            bool ok2 =
                load_bf16("txt_in.weight", eng->txt_in, eng->H, -1) &&
                load_bf16("time_in.in_layer.weight", eng->time_in_0, eng->H, 256) &&
                load_bf16("time_in.out_layer.weight", eng->time_in_1, eng->H, eng->H) &&
                load_bf16("double_stream_modulation_img.lin.weight", eng->early_mod_img, 6 * eng->H, eng->H) &&
                load_bf16("double_stream_modulation_txt.lin.weight", eng->early_mod_txt, 6 * eng->H, eng->H) &&
                load_bf16("single_stream_modulation.lin.weight", eng->single_mod_img, 3 * eng->H, eng->H) &&
                load_bf16("final_layer.adaLN_modulation.1.weight", eng->final_mod, 2 * eng->H, eng->H) &&
                load_bf16("final_layer.linear.weight", eng->final_lin, eng->in_ch, eng->H);
            if (!ok2) { delete eng; return -6; }
            eng->txt_in_dim = eng->txt_in.in_f;
            eng->flow_map = false;

            /* Auto-count double_blocks & single_blocks (supports INT8/W4/W6 & NVFP4!) */
            auto has_lin = [&](const std::string& stem) -> bool {
                return hdr.find(stem + ".weight") != hdr.end() || hdr.find(stem + ".qdata_nvfp4") != hdr.end();
            };
            int32_t nd = 0, ns = 0;
            while (nd < 128 && has_lin("double_blocks." + std::to_string(nd) + ".img_attn.proj")) ++nd;
            while (ns < 128 && has_lin("single_blocks." + std::to_string(ns) + ".linear1")) ++ns;
            if (nd <= 0 || ns <= 0) { delete eng; return -8; }
            eng->depth_early = nd;
            eng->depth_single = ns;
            eng->f2_double_blocks.resize(static_cast<size_t>(nd));
            eng->f2_single_blocks.resize(static_cast<size_t>(ns));

            int32_t expected_mlp_h = -1;
            for (int i = 0; i < nd; ++i) {
                std::string p = "double_blocks." + std::to_string(i);
                auto& db = eng->f2_double_blocks[static_cast<size_t>(i)];
                bool bok =
                    load_i8(p + ".img_attn.qkv", db.img_qkv, 3 * eng->H, eng->H) &&
                    load_i8(p + ".img_attn.proj", db.img_proj, eng->H, eng->H) &&
                    load_i8(p + ".img_mlp.0", db.img_mlp0, expected_mlp_h > 0 ? 2 * expected_mlp_h : -1, eng->H);
                if (!bok) { delete eng; return nvfp4_unsupported ? -11 : -8; }
                if (expected_mlp_h < 0) {
                    if ((db.img_mlp0.out_f % 512) != 0 || db.img_mlp0.out_f > 524288) { delete eng; return -8; }
                    expected_mlp_h = db.img_mlp0.out_f / 2;
                }
                bok =
                    load_i8(p + ".img_mlp.2", db.img_mlp2, eng->H, expected_mlp_h) &&
                    load_i8(p + ".txt_attn.qkv", db.txt_qkv, 3 * eng->H, eng->H) &&
                    load_i8(p + ".txt_attn.proj", db.txt_proj, eng->H, eng->H) &&
                    load_i8(p + ".txt_mlp.0", db.txt_mlp0, 2 * expected_mlp_h, eng->H) &&
                    load_i8(p + ".txt_mlp.2", db.txt_mlp2, eng->H, expected_mlp_h) &&
                    load_vec_bf16(p + ".img_attn.norm.query_norm.scale", 128, &db.img_q_norm) &&
                    load_vec_bf16(p + ".img_attn.norm.key_norm.scale", 128, &db.img_k_norm) &&
                    load_vec_bf16(p + ".txt_attn.norm.query_norm.scale", 128, &db.txt_q_norm) &&
                    load_vec_bf16(p + ".txt_attn.norm.key_norm.scale", 128, &db.txt_k_norm);
                if (!bok) { delete eng; return nvfp4_unsupported ? -11 : -8; }
            }
            for (int i = 0; i < ns; ++i) {
                std::string p = "single_blocks." + std::to_string(i);
                auto& sb = eng->f2_single_blocks[static_cast<size_t>(i)];
                I8Linear lin1_full;
                if (!load_i8(p + ".linear1", lin1_full, 3 * eng->H + 2 * expected_mlp_h, eng->H, /*track_unpack=*/false) ||
                    !load_i8(p + ".linear2", sb.lin2, eng->H, eng->H + expected_mlp_h) ||
                    !load_vec_bf16(p + ".norm.query_norm.scale", 128, &sb.q_norm) ||
                    !load_vec_bf16(p + ".norm.key_norm.scale", 128, &sb.k_norm)) {
                    delete eng; return nvfp4_unsupported ? -11 : -9;
                }
                if (lin1_full.kind == QuantKind::kNvfp4 && (((3 * eng->H) & 127) != 0 || ((2 * expected_mlp_h) & 127) != 0)) {
                    delete eng; return -9;
                }
                sb.lin1_qkv = slice_i8_rows(lin1_full, 0, 3 * eng->H);
                sb.lin1_mlp = slice_i8_rows(lin1_full, 3 * eng->H, 2 * expected_mlp_h);
                if (lin1_full.kind == QuantKind::kW4A8 || lin1_full.kind == QuantKind::kW6A8) {
                    if (((3 * eng->H) & 127) != 0 || ((2 * expected_mlp_h) & 127) != 0) eng->all_packed_fuseable = false;
                    size_t u_qkv = static_cast<size_t>(3 * eng->H) * static_cast<size_t>(eng->H);
                    size_t u_mlp = static_cast<size_t>(2 * expected_mlp_h) * static_cast<size_t>(eng->H);
                    size_t u_max = (u_qkv > u_mlp) ? u_qkv : u_mlp;
                    if (u_max > eng->max_packed_unpack_bytes) eng->max_packed_unpack_bytes = u_max;
                }
            }
            eng->mlp_h = expected_mlp_h;
            if (eng->mlp_h <= 0 || (eng->mlp_h % 256) != 0) { delete eng; return -9; }
        } else {
            eng->arch = FDIT_ARCH_FLUX3;
            if (!load_bf16("emb_in.image.weight", eng->emb_in_img)) { delete eng; return -6; }
            eng->H = eng->emb_in_img.out_f;
            eng->in_ch = eng->emb_in_img.in_f;
            if (eng->H <= 0 || (eng->H % 256) != 0 || eng->H > 65536 || eng->in_ch <= 0 || eng->in_ch > 4096) {
                delete eng; return -6;
            }
            eng->num_heads = eng->H / 128;

            bool ok =
                load_bf16("txt_in.weight", eng->txt_in, eng->H, -1) &&
                load_bf16("time_in.in_layer.weight", eng->time_in_0, eng->H, 256) &&
                load_bf16("time_in.out_layer.weight", eng->time_in_1, eng->H, eng->H) &&
                load_bf16("early_stream_modulations.image.lin.weight", eng->early_mod_img, 3 * eng->H, eng->H) &&
                load_bf16("early_stream_modulations.txt.lin.weight", eng->early_mod_txt, 3 * eng->H, eng->H) &&
                load_bf16("single_stream_modulations.image.lin.weight", eng->single_mod_img, 3 * eng->H, eng->H) &&
                load_bf16("single_stream_modulations.txt.lin.weight", eng->single_mod_txt, 3 * eng->H, eng->H) &&
                load_bf16("final_layer.image.adaLN_modulation.1.weight", eng->final_mod, 2 * eng->H, eng->H) &&
                load_bf16("final_layer.image.linear.weight", eng->final_lin, eng->in_ch, eng->H);
            if (!ok) { delete eng; return -6; }

            eng->txt_in_dim = eng->txt_in.in_f;
            eng->flow_map = (hdr.find("ref_time_in.in_layer.weight") != hdr.end());
            if (eng->flow_map) {
                if (!load_bf16("ref_time_in.in_layer.weight", eng->ref_time_in_0, eng->H, 256) ||
                    !load_bf16("ref_time_in.out_layer.weight", eng->ref_time_in_1, eng->H, eng->H)) {
                    delete eng; return -7;
                }
            }

            int32_t expected_mlp_h = -1;
            auto load_block = [&](const std::string& prefix, Flux3BlockW& blk) -> bool {
                if (!load_i8(prefix + ".qkv", blk.qkv, 3 * eng->H, eng->H)) return false;
                if (!load_i8(prefix + ".mlp_in", blk.mlp_in, expected_mlp_h > 0 ? 2 * expected_mlp_h : -1, eng->H)) return false;
                if (expected_mlp_h < 0) {
                    if ((blk.mlp_in.out_f % 512) != 0 || blk.mlp_in.out_f > 524288) return false;
                    expected_mlp_h = blk.mlp_in.out_f / 2;
                }
                if (blk.qkv.kind == QuantKind::kNvfp4 && blk.mlp_in.kind == QuantKind::kNvfp4) {
                    auto iq_s = hdr.find(prefix + ".qkv.smooth_inv");
                    auto im_s = hdr.find(prefix + ".mlp_in.smooth_inv");
                    if (iq_s == hdr.end() && im_s == hdr.end()) {
                        blk.shared_in_nvfp4_smooth = true;
                    } else if (iq_s != hdr.end() && im_s != hdr.end()) {
                        uint64_t lq = iq_s->second.end - iq_s->second.begin;
                        uint64_t lm = im_s->second.end - im_s->second.begin;
                        blk.shared_in_nvfp4_smooth = (lq == lm) &&
                            (memcmp(mf.data + data_base + iq_s->second.begin,
                                    mf.data + data_base + im_s->second.begin,
                                    static_cast<size_t>(lq)) == 0);
                    }
                }
                return load_i8(prefix + ".attn_out", blk.attn_out, eng->H, eng->H) &&
                       load_i8(prefix + ".mlp_out", blk.mlp_out, eng->H, expected_mlp_h) &&
                       load_vec_bf16(prefix + ".norm.query_norm.scale", 128, &blk.q_norm_scale) &&
                       load_vec_bf16(prefix + ".norm.key_norm.scale", 128, &blk.k_norm_scale);
            };

            eng->img_blocks.resize(static_cast<size_t>(eng->depth_early));
            eng->txt_blocks.resize(static_cast<size_t>(eng->depth_early));
            eng->single_blocks.resize(static_cast<size_t>(eng->depth_single));
            for (int i = 0; i < eng->depth_early; ++i) {
                if (!load_block("content_mode_blocks.image." + std::to_string(i), eng->img_blocks[static_cast<size_t>(i)]) ||
                    !load_block("txt_mode_blocks." + std::to_string(i), eng->txt_blocks[static_cast<size_t>(i)])) {
                    delete eng; return nvfp4_unsupported ? -11 : -8;
                }
            }
            for (int i = 0; i < eng->depth_single; ++i) {
                if (!load_block("single_blocks." + std::to_string(i), eng->single_blocks[static_cast<size_t>(i)])) {
                    delete eng; return nvfp4_unsupported ? -11 : -9;
                }
            }
            eng->mlp_h = expected_mlp_h;
            if (eng->mlp_h <= 0 || (eng->mlp_h % 256) != 0) { delete eng; return -9; }
        }

        /* Allocate reusable d_w_unpack (54 MiB FLUX.3 / 96 MiB FLUX.2) for fast large-M (M>128)
         * 1x unpack + 3-stage IMMA GEMM. Set FDIT_LOW_VRAM=1 (or graceful OOM fallback when dims
         * are 128/64-aligned) to run 100% zero-buffer via fused in-register wxa8_gemm_bf16! */
        if (eng->max_packed_unpack_bytes > 0) {
            const bool can_fuse_all = eng->all_packed_fuseable; /* #370 P2-2: exact per-layer check! */
            const bool want_low_vram = env_flag_enabled("FDIT_LOW_VRAM");
            if (!can_fuse_all || !want_low_vram) {
                void* raw_u = nullptr;
                cudaError_t eu = cudaMalloc(&raw_u, eng->max_packed_unpack_bytes);
                if (eu == cudaSuccess) {
                    eng->d_w_unpack = static_cast<int8_t*>(raw_u);
                } else if (!can_fuse_all) {
                    delete eng; return -10;
                } else {
                    (void)cudaGetLastError(); /* clear sticky OOM; run fused zero-buffer path */
                }
            }
        }

        const size_t hb = static_cast<size_t>(eng->H) * 2;
        const size_t early_mod_mult = (eng->arch == FDIT_ARCH_FLUX2) ? 6u : 3u;
        bool sok = true;
        for (int i = 0; i < 3 && sok; ++i) {
            void* hp = nullptr;
            sok = (cudaMalloc(&eng->d_temb[i], 256 * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                  (cudaHostAlloc(&hp, 256 * sizeof(__nv_bfloat16), cudaHostAllocPortable) == cudaSuccess);
            if (sok) eng->h_temb_pinned[i] = static_cast<__nv_bfloat16*>(hp);
        }
        sok = sok &&
            cudaMalloc(&eng->d_vec_tmp, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_vec_img, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_vec_zero, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_vec_tgt, hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_ei, early_mod_mult * hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_et, early_mod_mult * hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_si, 3 * hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_st, 3 * hb) == cudaSuccess &&
            cudaMalloc(&eng->d_mod_fin, 2 * hb) == cudaSuccess;
        if (!sok) { delete eng; return -10; }

        /* #322 P1: ensure all <=64KB synchronous default-stream H2D weight copies complete before
         * caller launches on a cudaStreamNonBlocking stream! */
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) { delete eng; return -11; }

        auto t1 = std::chrono::steady_clock::now();
        eng->load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        *out_engine = eng;
        return 0;
    } catch (...) {
        delete eng;
        return -99;
    }
}

FDIT_API void fdit_flux3_set_attn_mode(FditFlux3Engine* engine, int32_t mode, float sol_tau, int32_t keep_boundary) {
    if (!engine) return;
    if (mode != FDIT_ATTN_BF16_FA2 && mode != FDIT_ATTN_SAGE_INT8 &&
        mode != FDIT_ATTN_SAGE_INT8_SOL && mode != FDIT_ATTN_SAGE_INT8_SPARGE) {
        mode = FDIT_ATTN_SAGE_INT8;
    }
    engine->attn_mode = mode;
    if (isfinite(sol_tau)) engine->sol_tau = sol_tau;
    engine->sol_keep_boundary = (keep_boundary != 0);
}

FDIT_API void fdit_flux3_set_sparge_sim(FditFlux3Engine* engine, float k_sim_thr) {
    if (!engine || !isfinite(k_sim_thr)) return;
    if (k_sim_thr < 0.0f) k_sim_thr = 0.0f;
    if (k_sim_thr > 1.0f) k_sim_thr = 1.0f;
    engine->sparge_k_sim = k_sim_thr;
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
    out_stats->w4a8_layers = engine->w4a8_count;
    out_stats->w6a8_layers = engine->w6a8_count;
    out_stats->bf16_layers = engine->bf16_count;
    out_stats->hidden_size = engine->H;
    out_stats->num_heads = engine->num_heads;
    out_stats->depth_early = engine->depth_early;
    out_stats->depth_single = engine->depth_single;
    out_stats->flow_map = engine->flow_map ? 1 : 0;
    out_stats->txt_in_dim = engine->txt_in_dim;
    out_stats->arch = engine->arch;
    out_stats->nvfp4_layers = engine->nvfp4_count;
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
    if (!isfinite(timestep_f32) || (eng->flow_map && !isfinite(next_sigma_f32))) return -1;
    int64_t n_img64 = static_cast<int64_t>(lat_h) * lat_w;
    if (n_img64 > 262144 || n_img64 + txt_len > 300000) return -2;
    int32_t n_img = static_cast<int32_t>(n_img64);
    int32_t n_tot = n_img + txt_len;

    try {
        if (!eng->ensure_scratch(n_img, txt_len)) return -3;

        /* #322 P2-4: drain stream on any early error so immediate destroy() cannot free in-flight h_temb_pinned! */
        struct SyncOnEarlyExit {
            cudaStream_t s;
            bool active = false;
            ~SyncOnEarlyExit() { if (active) (void)cudaStreamSynchronize(s); }
        } sync_guard{stream, false};

        auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaSuccess;

        if (eng->arch == FDIT_ARCH_FLUX2) {
            /* ---- FLUX.2 (Klein 4B / Klein 9B / Dev): [txt, img] order, theta=2000, scale=1.0 ---- */
            sync_guard.active = true;
            e = eng->embed_time(0, timestep_f32, eng->time_in_0, eng->time_in_1, eng->d_vec_img, stream);
            if (e != cudaSuccess) return -10;

            if (eng->cached_pos_h != lat_h || eng->cached_pos_w != lat_w || eng->cached_pos_t != txt_len) {
                std::vector<float> h_pos(static_cast<size_t>(n_tot) * 4u, 0.0f);
                for (int32_t t = 0; t < txt_len; ++t) {
                    h_pos[static_cast<size_t>(t) * 4u + 3u] = static_cast<float>(t);
                }
                for (int32_t r = 0; r < lat_h; ++r) {
                    for (int32_t c = 0; c < lat_w; ++c) {
                        size_t idx = (static_cast<size_t>(txt_len) + static_cast<size_t>(r) * static_cast<size_t>(lat_w) + static_cast<size_t>(c)) * 4u;
                        h_pos[idx + 1u] = static_cast<float>(r);
                        h_pos[idx + 2u] = static_cast<float>(c);
                    }
                }
                /* #322 P1: stream-ordered async copy + sync before vector destruction */
                e = cudaMemcpyAsync(eng->d_pos_joint, h_pos.data(), h_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
                if (e != cudaSuccess) return -15;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -15;
                eng->cached_pos_h = lat_h;
                eng->cached_pos_w = lat_w;
                eng->cached_pos_t = txt_len;
            }

            const size_t img_bytes = static_cast<size_t>(n_img) * static_cast<size_t>(eng->H) * 2u;
            const size_t txt_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(eng->H) * 2u;
            const bool need_txt = !reuse_txt || !eng->txt_cache_valid || eng->cached_txt_len != txt_len;
            eng->last_txt_ms = 0.0;
            if (need_txt) {
                if (!txt_bf16) return -16;
                auto tt0 = std::chrono::steady_clock::now();
                e = fdit_bf16_gemm_bf16(eng->lt, txt_bf16, eng->txt_in.w, eng->d_txt_in_cache,
                                        eng->lt_ws, eng->lt_ws_bytes, txt_len, eng->H, eng->txt_in_dim, stream);
                if (e != cudaSuccess) return -18;
                eng->txt_cache_valid = true;
                eng->cached_txt_len = txt_len;
                e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess) return -18;
                eng->last_txt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
            }
            e = cudaMemcpyAsync(eng->d_txt_states, eng->d_txt_in_cache, txt_bytes, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return -19;

            e = fdit_transpose_2d_bf16(x_in_bf16, eng->d_patch_tmp, eng->in_ch, n_img, stream);
            if (e != cudaSuccess) return -30;
            e = fdit_bf16_gemm_bf16(eng->lt, eng->d_patch_tmp, eng->emb_in_img.w, eng->d_img_tok,
                                    eng->lt_ws, eng->lt_ws_bytes, n_img, eng->H, eng->in_ch, stream);
            if (e != cudaSuccess) return -31;

            e = eng->compute_mod(eng->d_vec_img, eng->early_mod_img,  eng->d_mod_ei, stream); if (e != cudaSuccess) return -32;
            e = eng->compute_mod(eng->d_vec_img, eng->early_mod_txt,  eng->d_mod_et, stream); if (e != cudaSuccess) return -33;
            e = eng->compute_mod(eng->d_vec_img, eng->single_mod_img, eng->d_mod_si, stream); if (e != cudaSuccess) return -34;

            for (int i = 0; i < eng->depth_early; ++i) {
                bool is_bnd = (i < 2);
                e = eng->run_f2_double_block(eng->f2_double_blocks[static_cast<size_t>(i)], txt_len, n_img, is_bnd, stream);
                if (e != cudaSuccess) return -40 - i;
            }

            e = cudaMemcpyAsync(eng->d_x_joint, eng->d_txt_states, txt_bytes, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return -50;
            e = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_x_joint) + txt_bytes,
                                eng->d_img_tok, img_bytes, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return -51;

            for (int i = 0; i < eng->depth_single; ++i) {
                bool is_bnd = (i < 2 || i >= eng->depth_single - 2);
                e = eng->run_f2_single_block(eng->f2_single_blocks[static_cast<size_t>(i)], n_tot, is_bnd, stream);
                if (e != cudaSuccess) return -100 - i;
            }

            e = eng->compute_mod(eng->d_vec_img, eng->final_mod, eng->d_mod_fin, stream);
            if (e != cudaSuccess) return -200;
            const uint8_t* mf_p = static_cast<const uint8_t*>(eng->d_mod_fin);
            const uint8_t* img_out_slice = static_cast<const uint8_t*>(eng->d_x_joint) + txt_bytes;
            e = fdit_adaln_bf16(img_out_slice, mf_p + static_cast<size_t>(eng->H) * 2u, mf_p,
                                eng->d_out, n_img, eng->H, 1e-6f, stream);
            if (e != cudaSuccess) return -201;
            e = fdit_bf16_gemm_bf16(eng->lt, eng->d_out, eng->final_lin.w, eng->d_patch_tmp,
                                    eng->lt_ws, eng->lt_ws_bytes, n_img, eng->in_ch, eng->H, stream);
            if (e != cudaSuccess) return -202;
            e = fdit_transpose_2d_bf16(eng->d_patch_tmp, out_bf16, n_img, eng->in_ch, stream);
            if (e != cudaSuccess) return -203;

            e = cudaStreamSynchronize(stream);
            sync_guard.active = false;
            if (e != cudaSuccess) return -204;
            eng->last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }

        /* 1. Time embeddings (t, 0, and optional next_sigma for flow_map SD; distinct pinned slots #282 P1-1!) */
        sync_guard.active = true;
        e = eng->embed_time(0, timestep_f32, eng->time_in_0, eng->time_in_1, eng->d_vec_img, stream);
        if (e != cudaSuccess) return -10;
        e = eng->embed_time(1, 0.0f, eng->time_in_0, eng->time_in_1, eng->d_vec_zero, stream);
        if (e != cudaSuccess) return -11;
        if (eng->flow_map) {
            e = eng->embed_time(2, next_sigma_f32, eng->ref_time_in_0, eng->ref_time_in_1, eng->d_vec_tgt, stream);
            if (e != cudaSuccess) return -12;
            e = fdit_add_bf16(eng->d_vec_img, eng->d_vec_tgt, eng->d_vec_img, eng->H, stream);
            if (e != cudaSuccess) return -13;
            e = fdit_add_bf16(eng->d_vec_zero, eng->d_vec_tgt, eng->d_vec_zero, eng->H, stream);
            if (e != cudaSuccess) return -14;
        }

        /* 2. Build & cache 4-axis RoPE position IDs on GPU (0 upload cost on steady steps; #322 P1 stream-safe!) */
        if (eng->cached_pos_h != lat_h || eng->cached_pos_w != lat_w || eng->cached_pos_t != txt_len) {
            std::vector<float> h_pos(static_cast<size_t>(n_tot) * 4, 0.0f);
            for (int32_t r = 0; r < lat_h; ++r) {
                for (int32_t c = 0; c < lat_w; ++c) {
                    size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(lat_w) + static_cast<size_t>(c)) * 4;
                    h_pos[idx + 1] = static_cast<float>(r) * 0.5f; /* image_rope_scale = 0.5 */
                    h_pos[idx + 2] = static_cast<float>(c) * 0.5f;
                }
            }
            for (int32_t t = 0; t < txt_len; ++t) {
                h_pos[static_cast<size_t>(n_img + t) * 4 + 3] = static_cast<float>(t);
            }
            e = cudaMemcpyAsync(eng->d_pos_joint, h_pos.data(), h_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return -15;
            e = cudaMemcpyAsync(eng->d_pos_txt, h_pos.data() + static_cast<size_t>(n_img) * 4,
                                static_cast<size_t>(txt_len) * 4 * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return -15;
            e = cudaStreamSynchronize(stream);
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
                                   txt_len, txt_len, eng->d_mod_et, nullptr, eng->d_pos_txt, true, stream);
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

        /* 6. 5x content_mode_blocks.image (image-only self-attention; always dense boundary blocks) */
        for (int i = 0; i < eng->depth_early; ++i) {
            e = eng->run_block(eng->img_blocks[static_cast<size_t>(i)], eng->d_img_tok,
                               n_img, n_img, eng->d_mod_ei, nullptr, eng->d_pos_joint, true, stream);
            if (e != cudaSuccess) return -40 - i;
        }

        /* 7. Concatenate [image, txt] -> d_x_joint */
        size_t img_bytes = static_cast<size_t>(n_img) * static_cast<size_t>(eng->H) * 2;
        size_t txt_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(eng->H) * 2;
        e = cudaMemcpyAsync(eng->d_x_joint, eng->d_img_tok, img_bytes, cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return -50;
        e = cudaMemcpyAsync(static_cast<uint8_t*>(eng->d_x_joint) + img_bytes,
                            eng->d_txt_states, txt_bytes, cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return -51;

        /* 8. 28x single_blocks (joint [image, txt] self-attention; first 2 & last 2 are boundary blocks!) */
        for (int i = 0; i < eng->depth_single; ++i) {
            bool is_bnd = (i < 2 || i >= eng->depth_single - 2);
            e = eng->run_block(eng->single_blocks[static_cast<size_t>(i)], eng->d_x_joint,
                               n_tot, n_img, eng->d_mod_si, eng->d_mod_st, eng->d_pos_joint, is_bnd, stream);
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
        sync_guard.active = false;
        if (e != cudaSuccess) return -204;
        eng->last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API void fdit_flux3_destroy(FditFlux3Engine* engine) {
    delete engine;
}

} /* extern "C" */
