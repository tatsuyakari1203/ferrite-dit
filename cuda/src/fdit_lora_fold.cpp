/*
 * Ferrite-DiT Phase S0-c -- Standalone C++17/CUDA ConvRot In-App LoRA Folder.
 *
 * Mirrors src/fold_lora_convrot.py faithfully with zero Python / zero PyTorch:
 *   - Supports multiple LoRAs merged in one pass (paths[], strengths[], count).
 *   - Supports Kohya (lora_down/lora_up + optional alpha) and Diffusers / ai-toolkit
 *     (lora_A/lora_B + optional alpha), underscore lora_unet_/lora_transformer_ keys,
 *     split q_proj/k_proj/v_proj -> qkv, to_q/to_k/to_v, FLUX.2 & FLUX.3 double/single blocks,
 *     and Qwen-Image-2.1 (FD-Q21-W5a) diffusion_model.transformer_blocks.{i}.* stems.
 *   - Supports BF16 / FP16 / FP32 LoRA weights and I8 / BF16 / FP16 / FP32 base weights.
 *   - Row-tiled streaming: ~40-64 MiB cudaMalloc peak (< 512 MiB total process VRAM).
 *   - Double-buffered cuBLASLt FP32 SGEMM + fdit_fwht256_f32 + pinned D2H overlapped with
 *     a persistent multi-threaded CPU row-quantizer (deterministic stochastic or RTN).
 *   - Preserves all unmodified tensors and raw __metadata__ JSON bit-identically.
 *   - 64-bit file I/O (> 8.8 GB checkpoints safe) + UTF-8 paths + atomic temp -> rename.
 *
 * Portable C++17: ASCII-only, MSVC /W4 and GCC/Clang -Wall -Wextra clean (0 warnings).
 */

#include "fdit_lora_fold.h"
#include "ferrite_dit_api.h"
#include "fdit_safetensors.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
  #include <process.h>
#else
  #include <errno.h>
  static_assert(sizeof(off_t) == 8, "64-bit off_t is required for >4 GiB checkpoints");
#endif

namespace {

constexpr size_t kDefaultTileBytes = 16u * 1024u * 1024u;  /* 16 MiB tile (~42 MiB cudaMalloc peak, <<512 MiB) */
constexpr size_t kMinTileBytes     = 1u * 1024u * 1024u;   /* 1 MiB floor */
constexpr size_t kMaxTileBytes     = 64u * 1024u * 1024u;  /* 64 MiB ceiling (<512 MiB VRAM) */
constexpr size_t kLtWorkspaceBytes = 4u * 1024u * 1024u;   /* 4 MiB cuBLASLt workspace */
constexpr size_t kWriteBufBytes    = 4u * 1024u * 1024u;   /* 4 MiB small-tensor write buffer */
constexpr size_t kMaxCachedABytes  = 32u * 1024u * 1024u;  /* cap pre-rotated A cache on GPU */

static std::atomic<uint64_t> g_tmp_seq{1};

static void set_err(char* buf, size_t cap, const char* fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
    buf[cap - 1] = '\0';
}

static bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max)() / a) return false;
    out = a * b;
    return true;
}

static bool add_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > (std::numeric_limits<uint64_t>::max)() - a) return false;
    out = a + b;
    return true;
}

static uint64_t dtype_elem_bytes(const std::string& dt) {
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1;
    return 0; /* unknown or sub-byte dtype */
}

static bool is_supported_float_dtype(const std::string& dt) {
    return dt == "F32" || dt == "BF16" || dt == "F16";
}

static bool tensor_numel(const fdit::StTensorInfo& info, uint64_t& out_n) {
    uint64_t n = 1;
    for (int64_t d : info.shape) {
        if (d < 0) return false;
        if (!mul_u64_checked(n, static_cast<uint64_t>(d), n)) return false;
    }
    out_n = n;
    return true;
}

static bool validate_tensor_bytes(const fdit::StTensorInfo& info) {
    if (info.end < info.begin) return false;
    uint64_t eb = dtype_elem_bytes(info.dtype);
    if (eb == 0) return true; /* allow unknown/sub-byte unmodified passthrough tensors */
    uint64_t n = 0;
    uint64_t expected = 0;
    if (!tensor_numel(info, n) || !mul_u64_checked(n, eb, expected)) return false;
    return (info.end - info.begin) == expected;
}

/* ---- Exact IEEE-754 / BF16 conversions (strict-aliasing safe via memcpy) ---- */

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); /* quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            /* Subnormal FP16 -> normalized FP32 */
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant ? (mant << 13) | 0x00400000u : 0u);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_f16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        uint16_t q = static_cast<uint16_t>((abs_u >> 13) & 0x03FFu);
        return static_cast<uint16_t>(sign | 0x7E00u | q);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u); /* overflow -> inf */
    }
    if (abs_u < 0x38800000u) {
        /* Subnormal or underflow to signed zero (mantissa bit 23 -> f16 bit 9 at exp=112 => shift=14). */
        if (abs_u < 0x33000000u) return sign;
        int shift = 126 - static_cast<int>(abs_u >> 23);
        uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
        uint32_t half = 1u << (shift - 1);
        uint32_t mask = (1u << shift) - 1u;
        uint32_t rem  = mant & mask;
        uint32_t res  = mant >> shift;
        if (rem > half || (rem == half && (res & 1u) != 0u)) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    uint32_t mant = abs_u & 0x007FFFFFu;
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = mant + 0x0FFFu + lsb;
    return static_cast<uint16_t>(sign | (exp + (rounded >> 13)));
}

static void convert_to_f32(const uint8_t* src, const std::string& dt, size_t n, float* dst) {
    if (dt == "F32") {
        std::memcpy(dst, src, n * sizeof(float));
    } else if (dt == "BF16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, src + i * 2u, 2u);
            dst[i] = bf16_to_f32(b);
        }
    } else if (dt == "F16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, src + i * 2u, 2u);
            dst[i] = f16_to_f32(h);
        }
    }
}

static void convert_from_f32(const float* src, const std::string& dt, size_t n, uint8_t* dst) {
    if (dt == "F32") {
        std::memcpy(dst, src, n * sizeof(float));
    } else if (dt == "BF16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = f32_to_bf16_rne(src[i]);
            std::memcpy(dst + i * 2u, &b, 2u);
        }
    } else if (dt == "F16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = f32_to_f16_rne(src[i]);
            std::memcpy(dst + i * 2u, &h, 2u);
        }
    }
}

static bool read_scalar_f32(const uint8_t* src, const fdit::StTensorInfo& info, float& out) {
    uint64_t n = 0;
    if (!tensor_numel(info, n) || n != 1) return false;
    if (info.dtype == "F32") {
        std::memcpy(&out, src, 4u);
    } else if (info.dtype == "BF16") {
        uint16_t b = 0;
        std::memcpy(&b, src, 2u);
        out = bf16_to_f32(b);
    } else if (info.dtype == "F16") {
        uint16_t h = 0;
        std::memcpy(&h, src, 2u);
        out = f16_to_f32(h);
    } else if (info.dtype == "F64") {
        double d = 0.0;
        std::memcpy(&d, src, 8u);
        out = static_cast<float>(d);
    } else if (info.dtype == "I32") {
        int32_t v = 0;
        std::memcpy(&v, src, 4u);
        out = static_cast<float>(v);
    } else if (info.dtype == "I64") {
        int64_t v = 0;
        std::memcpy(&v, src, 8u);
        out = static_cast<float>(v);
    } else if (info.dtype == "U8") {
        out = static_cast<float>(src[0]);
    } else {
        return false;
    }
    return std::isfinite(out) != 0;
}

/* ---- Deterministic CRC32 (matches Python zlib.crc32) + per-row xoshiro128+ ---- */

static uint32_t crc32_ieee(const char* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint8_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t stable_key_seed(const std::string& key, uint32_t user_seed) {
    uint32_t s = crc32_ieee(key.data(), key.size()) & 0x7FFFFFFFu;
    if (s == 0u) s = 1u;
    if (user_seed != 0u) {
        uint64_t m = (static_cast<uint64_t>(s) << 32) ^ static_cast<uint64_t>(user_seed);
        s = static_cast<uint32_t>(splitmix64(m) & 0x7FFFFFFFu);
        if (s == 0u) s = 1u;
    }
    return s;
}

struct RowRng {
    uint32_t s[4];

    explicit RowRng(uint32_t key_seed, uint64_t row_idx) {
        uint64_t st = (static_cast<uint64_t>(key_seed) * 0xD6E8FEB86659FD93ULL) ^
                      (row_idx + 0x9E3779B97F4A7C15ULL);
        uint64_t a = splitmix64(st);
        uint64_t b = splitmix64(st);
        s[0] = static_cast<uint32_t>(a);
        s[1] = static_cast<uint32_t>(a >> 32);
        s[2] = static_cast<uint32_t>(b);
        s[3] = static_cast<uint32_t>(b >> 32);
        if ((s[0] | s[1] | s[2] | s[3]) == 0u) s[0] = 1u;
    }

    static inline uint32_t rotl(uint32_t x, int k) {
        return (x << k) | (x >> (32 - k));
    }

    /* Uniform float in [0.0f, 1.0f). */
    inline float next_f32() {
        uint32_t r = s[0] + s[3];
        uint32_t t = s[1] << 9;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 11);
        return static_cast<float>(r >> 8) * (1.0f / 16777216.0f);
    }
};

/* ---- Portable UTF-8 64-bit Atomic File Writer (POSIX + Win32) ---- */

#ifdef _WIN32
static bool utf8_to_wide(const char* s, std::vector<wchar_t>& out) {
    if (!s || !s[0]) return false;
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, nullptr, 0);
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (wlen <= 0) {
        flags = 0;
        wlen = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
        if (wlen <= 0) return false;
    }
    out.resize(static_cast<size_t>(wlen));
    return MultiByteToWideChar(CP_UTF8, flags, s, -1, out.data(), wlen) > 0;
}
#endif

static bool files_refer_to_same_path(const char* a, const char* b) {
    if (!a || !b) return false;
    if (std::strcmp(a, b) == 0) return true;
#ifdef _WIN32
    std::vector<wchar_t> wa, wb;
    if (!utf8_to_wide(a, wa) || !utf8_to_wide(b, wb)) return false;
    HANDLE ha = CreateFileW(wa.data(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (ha == INVALID_HANDLE_VALUE) return false;
    HANDLE hb = CreateFileW(wb.data(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hb == INVALID_HANDLE_VALUE) {
        CloseHandle(ha);
        return false;
    }
    BY_HANDLE_FILE_INFORMATION ia{}, ib{};
    bool same = GetFileInformationByHandle(ha, &ia) && GetFileInformationByHandle(hb, &ib) &&
                ia.dwVolumeSerialNumber == ib.dwVolumeSerialNumber &&
                ia.nFileIndexHigh == ib.nFileIndexHigh &&
                ia.nFileIndexLow == ib.nFileIndexLow;
    CloseHandle(ha);
    CloseHandle(hb);
    return same;
#else
    struct stat sa{}, sb{};
    if (::stat(a, &sa) != 0 || ::stat(b, &sb) != 0) return false;
    return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
#endif
}

class AtomicFileWriter {
public:
    AtomicFileWriter() = default;
    AtomicFileWriter(const AtomicFileWriter&) = delete;
    AtomicFileWriter& operator=(const AtomicFileWriter&) = delete;

    ~AtomicFileWriter() { abort(); }

    bool open(const char* dst_path, char* err, size_t err_cap) {
        abort();
        if (!dst_path || !dst_path[0]) {
            set_err(err, err_cap, "empty output path");
            return false;
        }
        dst_ = dst_path;
        uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        int pid = _getpid();
#else
        int pid = static_cast<int>(::getpid());
#endif
        tmp_ = dst_ + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
        buf_.reserve(kWriteBufBytes);
        bytes_written_ = 0;

#ifdef _WIN32
        if (!utf8_to_wide(tmp_.c_str(), wtmp_) || !utf8_to_wide(dst_.c_str(), wdst_)) {
            set_err(err, err_cap, "invalid UTF-8 output path");
            tmp_.clear();
            return false;
        }
        hfile_ = CreateFileW(wtmp_.data(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hfile_ == INVALID_HANDLE_VALUE) {
            set_err(err, err_cap, "failed to create temp output file (win32 err=%lu)",
                    static_cast<unsigned long>(GetLastError()));
            tmp_.clear();
            return false;
        }
#else
        fd_ = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) {
            set_err(err, err_cap, "failed to create temp output file: %s", std::strerror(errno));
            tmp_.clear();
            return false;
        }
#endif
        return true;
    }

    uint64_t position() const { return bytes_written_; }

    bool write(const void* data, size_t len, char* err, size_t err_cap) {
        if (len == 0) return true;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        if (buf_.size() <= kWriteBufBytes && len <= kWriteBufBytes - buf_.size()) {
            buf_.insert(buf_.end(), p, p + len);
            bytes_written_ += static_cast<uint64_t>(len);
            return true;
        }
        if (!flush(err, err_cap)) return false;
        if (len < (kWriteBufBytes / 2u)) {
            buf_.insert(buf_.end(), p, p + len);
            bytes_written_ += static_cast<uint64_t>(len);
            return true;
        }
        if (!write_raw(p, len, err, err_cap)) return false;
        bytes_written_ += static_cast<uint64_t>(len);
        return true;
    }

    bool write_zeros(size_t len, char* err, size_t err_cap) {
        if (len == 0) return true;
        static const uint8_t kZeroChunk[65536] = {};
        size_t rem = len;
        while (rem > 0) {
            size_t step = (std::min)(rem, sizeof(kZeroChunk));
            if (!write(kZeroChunk, step, err, err_cap)) return false;
            rem -= step;
        }
        return true;
    }

    bool write_at(uint64_t offset, const void* data, size_t len, char* err, size_t err_cap) {
        if (len == 0) return true;
        const uint64_t max_i64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
        if (offset > max_i64 || static_cast<uint64_t>(len) > max_i64 - offset) {
            set_err(err, err_cap, "write_at offset exceeds INT64_MAX");
            return false;
        }
        if (!flush(err, err_cap)) return false;
        const uint8_t* p = static_cast<const uint8_t*>(data);
#ifdef _WIN32
        LARGE_INTEGER cur_pos{};
        LARGE_INTEGER zero{};
        if (!SetFilePointerEx(hfile_, zero, &cur_pos, FILE_CURRENT)) {
            set_err(err, err_cap, "SetFilePointerEx query failed (win32 err=%lu)",
                    static_cast<unsigned long>(GetLastError()));
            return false;
        }
        LARGE_INTEGER target{};
        target.QuadPart = static_cast<LONGLONG>(offset);
        if (!SetFilePointerEx(hfile_, target, nullptr, FILE_BEGIN)) {
            set_err(err, err_cap, "SetFilePointerEx seek failed (win32 err=%lu)",
                    static_cast<unsigned long>(GetLastError()));
            return false;
        }
        bool ok = write_raw(p, len, err, err_cap);
        if (!SetFilePointerEx(hfile_, cur_pos, nullptr, FILE_BEGIN) && ok) {
            set_err(err, err_cap, "SetFilePointerEx restore failed (win32 err=%lu)",
                    static_cast<unsigned long>(GetLastError()));
            return false;
        }
        return ok;
#else
        size_t done = 0;
        while (done < len) {
            size_t chunk = (std::min)(len - done, static_cast<size_t>(256u * 1024u * 1024u));
            ssize_t w = ::pwrite(fd_, p + done, chunk, static_cast<off_t>(offset + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                set_err(err, err_cap, "pwrite failed: %s", std::strerror(errno));
                return false;
            }
            if (w == 0) {
                set_err(err, err_cap, "pwrite returned 0 bytes");
                return false;
            }
            done += static_cast<size_t>(w);
        }
        return true;
#endif
    }

    bool commit(uint64_t& out_size, char* err, size_t err_cap) {
        if (!flush(err, err_cap)) {
            abort();
            return false;
        }
#ifdef _WIN32
        BOOL closed = CloseHandle(hfile_);
        hfile_ = INVALID_HANDLE_VALUE;
        if (!closed) {
            set_err(err, err_cap, "CloseHandle failed (win32 err=%lu)",
                    static_cast<unsigned long>(GetLastError()));
            DeleteFileW(wtmp_.data());
            tmp_.clear();
            return false;
        }
        if (!MoveFileExW(wtmp_.data(), wdst_.data(), MOVEFILE_REPLACE_EXISTING)) {
            set_err(err, err_cap, "MoveFileExW failed (win32 err=%lu)",
                    static_cast<unsigned long>(GetLastError()));
            DeleteFileW(wtmp_.data());
            tmp_.clear();
            return false;
        }
#else
        int rc = ::close(fd_);
        fd_ = -1;
        if (rc != 0) {
            set_err(err, err_cap, "close failed: %s", std::strerror(errno));
            (void)::unlink(tmp_.c_str());
            tmp_.clear();
            return false;
        }
        if (::rename(tmp_.c_str(), dst_.c_str()) != 0) {
            set_err(err, err_cap, "atomic rename failed: %s", std::strerror(errno));
            (void)::unlink(tmp_.c_str());
            tmp_.clear();
            return false;
        }
#endif
        out_size = bytes_written_;
        tmp_.clear();
        committed_ = true;
        return true;
    }

    void abort() {
        buf_.clear();
#ifdef _WIN32
        if (hfile_ != INVALID_HANDLE_VALUE) {
            CloseHandle(hfile_);
            hfile_ = INVALID_HANDLE_VALUE;
        }
        if (!tmp_.empty() && !committed_) {
            DeleteFileW(wtmp_.data());
        }
        wtmp_.clear();
        wdst_.clear();
#else
        if (fd_ >= 0) {
            (void)::close(fd_);
            fd_ = -1;
        }
        if (!tmp_.empty() && !committed_) {
            (void)::unlink(tmp_.c_str());
        }
#endif
        tmp_.clear();
        committed_ = false;
    }

private:
    bool flush(char* err, size_t err_cap) {
        if (buf_.empty()) return true;
        bool ok = write_raw(buf_.data(), buf_.size(), err, err_cap);
        buf_.clear();
        return ok;
    }

    bool write_raw(const uint8_t* p, size_t len, char* err, size_t err_cap) {
        size_t done = 0;
        while (done < len) {
#ifdef _WIN32
            DWORD chunk = static_cast<DWORD>((std::min)(len - done, static_cast<size_t>(64u * 1024u * 1024u)));
            DWORD nw = 0;
            if (!WriteFile(hfile_, p + done, chunk, &nw, nullptr) || nw == 0) {
                set_err(err, err_cap, "WriteFile failed (win32 err=%lu)",
                        static_cast<unsigned long>(GetLastError()));
                return false;
            }
            done += static_cast<size_t>(nw);
#else
            size_t chunk = (std::min)(len - done, static_cast<size_t>(256u * 1024u * 1024u));
            ssize_t nw = ::write(fd_, p + done, chunk);
            if (nw < 0) {
                if (errno == EINTR) continue;
                set_err(err, err_cap, "write failed: %s", std::strerror(errno));
                return false;
            }
            if (nw == 0) {
                set_err(err, err_cap, "write returned 0 bytes");
                return false;
            }
            done += static_cast<size_t>(nw);
#endif
        }
        return true;
    }

    std::string dst_;
    std::string tmp_;
    std::vector<uint8_t> buf_;
    uint64_t bytes_written_ = 0;
    bool committed_ = false;
#ifdef _WIN32
    std::vector<wchar_t> wtmp_;
    std::vector<wchar_t> wdst_;
    HANDLE hfile_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

/* ---- JSON helpers (raw __metadata__ preservation + comfy_quant parsing) ---- */

static bool extract_raw_metadata_json(const uint8_t* data, size_t file_size, std::string& out_raw) {
    out_raw.clear();
    if (file_size < 8) return false;
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, data, 8u);
    if (hdr_len == 0 || hdr_len > (128ULL << 20) || hdr_len > file_size - 8) return false;
    fdit::JsonCursor cur{reinterpret_cast<const char*>(data + 8), static_cast<size_t>(hdr_len), 0};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        cur.skip_ws();
        size_t val_start = cur.pos;
        if (!cur.skip_value()) return false;
        size_t val_end = cur.pos;
        if (key == "__metadata__") {
            /* Preserve exact JSON object bytes verbatim (ignore JSON null). */
            if (val_end > val_start && cur.s[val_start] == '{') {
                out_raw.assign(cur.s + val_start, val_end - val_start);
            }
            return true;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

static void append_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                    out.append(esc);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

static bool is_power_of_4(int32_t v) {
    if (v < 4) return false;
    uint32_t u = static_cast<uint32_t>(v);
    return (u & (u - 1u)) == 0u && (u & 0x55555555u) != 0u;
}

static bool parse_comfy_quant_json(const uint8_t* ptr, size_t len, bool& convrot, int32_t& group_size) {
    convrot = false;
    group_size = 256;
    if (!ptr || len == 0) return false;
    fdit::JsonCursor cur{reinterpret_cast<const char*>(ptr), len, 0};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        cur.skip_ws();
        if (key == "convrot") {
            if (cur.pos + 4 <= cur.len && std::memcmp(cur.s + cur.pos, "true", 4) == 0) {
                convrot = true;
                cur.pos += 4;
            } else if (cur.pos + 5 <= cur.len && std::memcmp(cur.s + cur.pos, "false", 5) == 0) {
                convrot = false;
                cur.pos += 5;
            } else {
                uint64_t bv = 0;
                if (!cur.parse_u64(bv)) return false;
                convrot = (bv != 0);
            }
        } else if (key == "convrot_groupsize") {
            uint64_t gv = 0;
            if (!cur.parse_u64(gv) || gv == 0 || gv > static_cast<uint64_t>(INT32_MAX)) return false;
            group_size = static_cast<int32_t>(gv);
        } else {
            if (!cur.skip_value()) return false;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

/* ---- Regular Radix-4 Hadamard Butterfly on CPU (exact for any power-of-4 group_size) ---- */

static void fwht_regular_radix4_cpu(float* x, int64_t rows, int64_t K, int32_t group_size) {
    const int64_t groups = K / group_size;
    const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(group_size));
    for (int64_t r = 0; r < rows; ++r) {
        float* row = x + r * K;
        for (int64_t g = 0; g < groups; ++g) {
            float* v = row + g * group_size;
            for (int32_t stride = 1; stride < group_size; stride *= 4) {
                const int32_t step = stride * 4;
                for (int32_t base = 0; base < group_size; base += step) {
                    for (int32_t j = 0; j < stride; ++j) {
                        float x0 = v[base + j];
                        float x1 = v[base + j + stride];
                        float x2 = v[base + j + stride * 2];
                        float x3 = v[base + j + stride * 3];
                        float s = (x0 + x3) + (x1 + x2);
                        v[base + j]              = s - 2.0f * x3;
                        v[base + j + stride]     = s - 2.0f * x2;
                        v[base + j + stride * 2] = s - 2.0f * x1;
                        v[base + j + stride * 3] = s - 2.0f * x0;
                    }
                }
            }
            for (int32_t i = 0; i < group_size; ++i) {
                v[i] *= inv_sqrt_g;
            }
        }
    }
}

/* ---- Persistent CPU ThreadPool (spawned once per fold call) ---- */

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) {
        if (n_threads <= 1) return;
        workers_.reserve(static_cast<size_t>(n_threads));
        try {
            for (int i = 0; i < n_threads; ++i) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    ~ThreadPool() { shutdown(); }

    void shutdown() noexcept {
        if (workers_.empty()) return;
        try {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_work_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
        } catch (...) {
            /* noexcept teardown path */
        }
        workers_.clear();
    }

    int size() const { return workers_.empty() ? 1 : static_cast<int>(workers_.size()); }

    /* Run fn(tid, begin_row, end_row) across rows [0, total_rows). */
    void parallel_rows(int64_t total_rows, const std::function<void(int, int64_t, int64_t)>& fn) {
        if (total_rows <= 0) return;
        if (workers_.empty() || total_rows < 32) {
            fn(0, 0, total_rows);
            return;
        }
        const int n = static_cast<int>((std::min<int64_t>)(static_cast<int64_t>(workers_.size()), total_rows));
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = &fn;
            task_exc_ = nullptr;
            total_rows_ = total_rows;
            active_workers_ = n;
            remaining_ = n;
            next_tid_ = 0;
            ++gen_;
        }
        cv_work_.notify_all();
        std::exception_ptr exc;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0; });
            task_fn_ = nullptr;
            exc = std::move(task_exc_);
            task_exc_ = nullptr;
        }
        if (exc) {
            std::rethrow_exception(exc);
        }
    }

private:
    void worker_loop() {
        uint64_t seen_gen = 0;
        while (true) {
            int tid = -1;
            int n = 0;
            int64_t rows = 0;
            const std::function<void(int, int64_t, int64_t)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_gen]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                if (next_tid_ < active_workers_) {
                    tid = next_tid_++;
                    n = active_workers_;
                    rows = total_rows_;
                    fn = task_fn_;
                }
            }
            if (fn && tid >= 0) {
                std::exception_ptr local_exc;
                try {
                    int64_t r0 = (rows * tid) / n;
                    int64_t r1 = (rows * (tid + 1)) / n;
                    if (r1 > r0) (*fn)(tid, r0, r1);
                } catch (...) {
                    local_exc = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (local_exc && !task_exc_) {
                    task_exc_ = std::move(local_exc);
                }
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int, int64_t, int64_t)>* task_fn_ = nullptr;
    std::exception_ptr task_exc_;
    int64_t total_rows_ = 0;
    int active_workers_ = 0;
    int remaining_ = 0;
    int next_tid_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

/* ---- Safetensors Opened File Wrapper & LoRA Key Mapping ---- */

static bool verify_non_overlapping_tensors(
    const std::unordered_map<std::string, fdit::StTensorInfo>& tensors,
    std::string& bad_key)
{
    using Entry = std::pair<const std::string, fdit::StTensorInfo>;
    std::vector<const Entry*> ordered;
    ordered.reserve(tensors.size());
    for (const auto& kv : tensors) {
        ordered.push_back(&kv);
    }
    /* Order zero-byte [x, x] before non-empty [x, y] at the same start offset. */
    std::sort(ordered.begin(), ordered.end(), [](const Entry* a, const Entry* b) {
        if (a->second.begin != b->second.begin) return a->second.begin < b->second.begin;
        if (a->second.end != b->second.end) return a->second.end < b->second.end;
        return a->first < b->first;
    });
    uint64_t prev_end = 0;
    for (const Entry* e : ordered) {
        if (e->second.end < e->second.begin || e->second.begin < prev_end) {
            bad_key = e->first;
            return false;
        }
        prev_end = e->second.end;
    }
    return true;
}

struct OpenStFile {
    std::string path;
    fdit::MappedFile map;
    uint64_t data_base_off = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> tensors;

    int32_t open(const char* p, char* err, size_t err_cap) {
        path = p;
        if (!map.open_ro(p)) {
            set_err(err, err_cap, "cannot open safetensors file: %s", p);
            return FDIT_LORA_ERR_IO;
        }
        if (!fdit::parse_safetensors_header(map.data, map.size, data_base_off, tensors)) {
            set_err(err, err_cap, "invalid safetensors header: %s", p);
            map.close_file();
            tensors.clear();
            return FDIT_LORA_ERR_PARSE;
        }
        std::string overlap_key;
        if (!verify_non_overlapping_tensors(tensors, overlap_key)) {
            set_err(err, err_cap, "overlapping safetensors data_offsets at %s in %s",
                    overlap_key.c_str(), p);
            map.close_file();
            tensors.clear();
            return FDIT_LORA_ERR_PARSE;
        }
        return FDIT_LORA_OK;
    }

    const uint8_t* ptr_of(const fdit::StTensorInfo& info) const {
        return map.data + data_base_off + info.begin;
    }
};

static bool starts_with(const std::string& s, const char* prefix) {
    size_t plen = std::strlen(prefix);
    return s.size() >= plen && s.compare(0, plen, prefix) == 0;
}

static bool ends_with(const std::string& s, const char* suffix) {
    size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

static std::string strip_known_prefixes(const std::string& key) {
    std::string s = key;
    static const char* const kPrefixes[] = {
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
    };
    for (int pass = 0; pass < 4; ++pass) {
        bool stripped = false;
        for (const char* p : kPrefixes) {
            if (starts_with(s, p)) {
                s.erase(0, std::strlen(p));
                stripped = true;
                break;
            }
        }
        if (!stripped) break;
    }
    return s;
}

static std::string dots_to_underscores(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c == '.') c = '_';
    }
    return out;
}

static std::string basename_of(const std::string& path) {
    size_t p = path.find_last_of("/\\");
    return (p == std::string::npos) ? path : path.substr(p + 1);
}

static bool parse_block_index_suffix(
    const std::string& stem,
    const char* prefix,
    char sep,
    std::string& out_idx,
    std::string& out_rest)
{
    if (!starts_with(stem, prefix)) return false;
    size_t pos = std::strlen(prefix);
    size_t start = pos;
    while (pos < stem.size() && stem[pos] >= '0' && stem[pos] <= '9') ++pos;
    if (pos == start || pos >= stem.size() || stem[pos] != sep) return false;
    out_idx = stem.substr(start, pos - start);
    out_rest = stem.substr(pos + 1);
    return !out_rest.empty();
}

/* Qwen-Image-2.1 (FD-Q21-W5a) native linear targets inside transformer_blocks.{i}. */
static bool is_qwen_linear_suffix(const std::string& rest, bool under) {
    static const char* const kDotted[] = {
        "attn.to_q", "attn.to_k", "attn.to_v",
        "attn.to_out.0", "img_mlp.gate_up", "img_mlp.out",
    };
    static const char* const kUnderscored[] = {
        "attn_to_q", "attn_to_k", "attn_to_v",
        "attn_to_out_0", "img_mlp_gate_up", "img_mlp_out",
    };
    const char* const* tab = under ? kUnderscored : kDotted;
    for (int i = 0; i < 6; ++i) {
        if (rest == tab[i]) return true;
    }
    return false;
}

struct ResolvedTarget {
    std::string base_key;
    int64_t row_offset = 0;
    int64_t row_len = 0;
};

struct BaseKeyIndex {
    const std::unordered_map<std::string, fdit::StTensorInfo>& base_tensors;
    std::unordered_map<std::string, std::string> stripped_to_base;
    std::unordered_map<std::string, std::string> underscore_to_base;

    explicit BaseKeyIndex(const std::unordered_map<std::string, fdit::StTensorInfo>& bt)
        : base_tensors(bt)
    {
        stripped_to_base.reserve(bt.size());
        underscore_to_base.reserve(bt.size());
        for (const auto& kv : bt) {
            const std::string& bk = kv.first;
            if (ends_with(bk, ".weight")) {
                std::string no_w = bk.substr(0, bk.size() - 7u);
                std::string stem = strip_known_prefixes(no_w);
                stripped_to_base.emplace(stem, bk);
                underscore_to_base.emplace(dots_to_underscores(stem), bk);
            }
        }
    }

    bool lookup_full(const std::string& stem, ResolvedTarget& out) const {
        auto it = stripped_to_base.find(stem);
        if (it == stripped_to_base.end()) return false;
        const auto& info = base_tensors.at(it->second);
        if (info.shape.size() != 2 || info.shape[0] <= 0 || info.shape[1] <= 0) return false;
        out.base_key = it->second;
        out.row_offset = 0;
        out.row_len = info.shape[0];
        return true;
    }

    bool lookup_third(const std::string& qkv_stem, int idx, ResolvedTarget& out) const {
        auto it = stripped_to_base.find(qkv_stem);
        if (it == stripped_to_base.end()) return false;
        const auto& info = base_tensors.at(it->second);
        if (info.shape.size() != 2 || info.shape[0] <= 0 || (info.shape[0] % 3) != 0) return false;
        int64_t third = info.shape[0] / 3;
        out.base_key = it->second;
        out.row_offset = static_cast<int64_t>(idx) * third;
        out.row_len = third;
        return true;
    }

    bool lookup_single_linear1_slice(const std::string& lin1_stem, int idx, bool is_mlp, ResolvedTarget& out) const {
        auto it = stripped_to_base.find(lin1_stem);
        if (it == stripped_to_base.end()) return false;
        const auto& info = base_tensors.at(it->second);
        if (info.shape.size() != 2) return false;
        int64_t M = info.shape[0];
        int64_t H = info.shape[1]; /* FLUX.2 single_blocks.N.linear1 is [3*H + mlp_in, H] */
        if (H <= 0 || M <= 3 * H) return false;
        out.base_key = it->second;
        if (is_mlp) {
            out.row_offset = 3 * H;
            out.row_len = M - 3 * H;
        } else {
            out.row_offset = static_cast<int64_t>(idx) * H;
            out.row_len = H;
        }
        return true;
    }

    bool resolve_diffusers_double(const std::string& bidx, const std::string& rest, bool under, ResolvedTarget& out) const {
        std::string pfx = "double_blocks." + bidx + ".";
        auto eq = [under, &rest](const char* dotted, const char* underscored) {
            return rest == (under ? underscored : dotted);
        };
        if (eq("attn.to_q", "attn_to_q")) return lookup_third(pfx + "img_attn.qkv", 0, out);
        if (eq("attn.to_k", "attn_to_k")) return lookup_third(pfx + "img_attn.qkv", 1, out);
        if (eq("attn.to_v", "attn_to_v")) return lookup_third(pfx + "img_attn.qkv", 2, out);
        if (eq("attn.add_q_proj", "attn_add_q_proj")) return lookup_third(pfx + "txt_attn.qkv", 0, out);
        if (eq("attn.add_k_proj", "attn_add_k_proj")) return lookup_third(pfx + "txt_attn.qkv", 1, out);
        if (eq("attn.add_v_proj", "attn_add_v_proj")) return lookup_third(pfx + "txt_attn.qkv", 2, out);
        if (eq("attn.to_out.0", "attn_to_out_0") || eq("attn.to_out", "attn_to_out")) {
            return lookup_full(pfx + "img_attn.proj", out);
        }
        if (eq("attn.to_add_out", "attn_to_add_out")) return lookup_full(pfx + "txt_attn.proj", out);
        if (eq("ff.net.0.proj", "ff_net_0_proj") || eq("ff.linear_in", "ff_linear_in")) {
            return lookup_full(pfx + "img_mlp.0", out);
        }
        if (eq("ff.net.2", "ff_net_2") || eq("ff.linear_out", "ff_linear_out")) {
            return lookup_full(pfx + "img_mlp.2", out);
        }
        if (eq("ff_context.net.0.proj", "ff_context_net_0_proj") ||
            eq("ff_context.linear_in", "ff_context_linear_in")) {
            return lookup_full(pfx + "txt_mlp.0", out);
        }
        if (eq("ff_context.net.2", "ff_context_net_2") ||
            eq("ff_context.linear_out", "ff_context_linear_out")) {
            return lookup_full(pfx + "txt_mlp.2", out);
        }
        if (eq("norm1.linear", "norm1_linear")) return lookup_full(pfx + "img_mod.lin", out);
        if (eq("norm1_context.linear", "norm1_context_linear")) return lookup_full(pfx + "txt_mod.lin", out);
        return false;
    }

    bool resolve_diffusers_single(const std::string& bidx, const std::string& rest, bool under, ResolvedTarget& out) const {
        std::string pfx = "single_blocks." + bidx + ".";
        auto eq = [under, &rest](const char* dotted, const char* underscored) {
            return rest == (under ? underscored : dotted);
        };
        if (eq("attn.to_qkv_mlp_proj", "attn_to_qkv_mlp_proj")) {
            return lookup_full(pfx + "linear1", out);
        }
        if (eq("attn.to_out", "attn_to_out") || eq("attn.to_out.0", "attn_to_out_0") ||
            eq("proj_out", "proj_out")) {
            return lookup_full(pfx + "linear2", out) || lookup_full(pfx + "attn_out", out);
        }
        if (eq("attn.to_q", "attn_to_q")) {
            return lookup_single_linear1_slice(pfx + "linear1", 0, false, out) ||
                   lookup_third(pfx + "qkv", 0, out);
        }
        if (eq("attn.to_k", "attn_to_k")) {
            return lookup_single_linear1_slice(pfx + "linear1", 1, false, out) ||
                   lookup_third(pfx + "qkv", 1, out);
        }
        if (eq("attn.to_v", "attn_to_v")) {
            return lookup_single_linear1_slice(pfx + "linear1", 2, false, out) ||
                   lookup_third(pfx + "qkv", 2, out);
        }
        if (eq("proj_mlp", "proj_mlp")) {
            return lookup_single_linear1_slice(pfx + "linear1", 0, true, out) ||
                   lookup_full(pfx + "mlp_in", out);
        }
        if (eq("ff.net.0.proj", "ff_net_0_proj") || eq("ff.linear_in", "ff_linear_in")) {
            return lookup_full(pfx + "mlp_in", out);
        }
        if (eq("ff.net.2", "ff_net_2") || eq("ff.linear_out", "ff_linear_out")) {
            return lookup_full(pfx + "mlp_out", out);
        }
        if (eq("norm.linear", "norm_linear")) return lookup_full(pfx + "modulation.lin", out);
        return false;
    }

    /* Qwen-Image-2.1 stem mapping: diffusion_model.transformer_blocks.{i}.{suffix} and bare
     * transformer_blocks.{i}.{suffix} fold onto the canonical FD-Q21-W5a base tensor
     * transformer_blocks.{i}.{suffix}.weight; Kohya lora_unet_/lora_transformer_ underscore
     * forms (transformer_blocks_{i}_{suffix}, incl. an optional diffusion_model_ infix) map
     * via the underscore index. Fail-closed: every path requires a real base tensor match. */
    bool resolve_qwen(const std::string& stem, ResolvedTarget& out) const {
        std::string bidx, rest;
        /* Dotted form (diffusers / ai-toolkit): identity onto the canonical base name. */
        if (parse_block_index_suffix(stem, "transformer_blocks.", '.', bidx, rest) &&
            is_qwen_linear_suffix(rest, false)) {
            return lookup_full("transformer_blocks." + bidx + "." + rest, out);
        }
        /* Underscore form (Kohya), optional diffusion_model_ infix after lora_unet_/lora_transformer_. */
        std::string u = stem;
        if (starts_with(u, "diffusion_model_")) u.erase(0, 16u);
        if (parse_block_index_suffix(u, "transformer_blocks_", '_', bidx, rest) &&
            is_qwen_linear_suffix(rest, true)) {
            auto uit = underscore_to_base.find("transformer_blocks_" + bidx + "_" + rest);
            if (uit != underscore_to_base.end()) {
                const auto& info = base_tensors.at(uit->second);
                if (info.shape.size() == 2 && info.shape[0] > 0 && info.shape[1] > 0) {
                    out.base_key = uit->second;
                    out.row_offset = 0;
                    out.row_len = info.shape[0];
                    return true;
                }
            }
        }
        return false;
    }

    bool resolve(const std::string& lora_prefix, ResolvedTarget& out) const {
        std::string stem = strip_known_prefixes(lora_prefix);

        /* 1. Direct canonical dotted match (FLUX.2 / FLUX.3 native). */
        if (lookup_full(stem, out)) return true;

        /* 2. Split q_proj/k_proj/v_proj -> qkv (FLUX.3 fused qkv, matches comfy/lora.py:352-359)
         *    and generic to_q/to_k/to_v -> qkv. */
        static const char* const kSplitQkv[2][3] = {
            {".q_proj", ".k_proj", ".v_proj"},
            {".to_q",   ".to_k",   ".to_v"},
        };
        for (int g = 0; g < 2; ++g) {
            for (int i = 0; i < 3; ++i) {
                if (ends_with(stem, kSplitQkv[g][i])) {
                    std::string qkv = stem.substr(0, stem.size() - std::strlen(kSplitQkv[g][i])) + ".qkv";
                    if (lookup_third(qkv, i, out)) return true;
                }
            }
        }

        /* 2b. Qwen-Image-2.1 native transformer_blocks.{i}.* stems (FD-Q21-W5a). */
        if (resolve_qwen(stem, out)) return true;

        /* 3. Diffusers / ai-toolkit dotted block keys. */
        std::string bidx, rest;
        if (parse_block_index_suffix(stem, "transformer_blocks.", '.', bidx, rest)) {
            if (resolve_diffusers_double(bidx, rest, false, out)) return true;
        }
        if (parse_block_index_suffix(stem, "single_transformer_blocks.", '.', bidx, rest)) {
            if (resolve_diffusers_single(bidx, rest, false, out)) return true;
        }

        /* 4. Top-level Diffusers FLUX.2 / FLUX.3 dotted aliases. */
        static const std::pair<const char*, const char*> kTopAliases[] = {
            {"x_embedder", "img_in"},
            {"context_embedder", "txt_in"},
            {"proj_out", "final_layer.linear"},
            {"time_text_embed.timestep_embedder.linear_1", "time_in.in_layer"},
            {"time_text_embed.timestep_embedder.linear_2", "time_in.out_layer"},
            {"double_stream_modulation_img.linear", "double_stream_modulation_img.lin"},
            {"double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin"},
            {"single_stream_modulation.linear", "single_stream_modulation.lin"},
        };
        for (const auto& kv : kTopAliases) {
            if (stem == kv.first && lookup_full(kv.second, out)) return true;
        }

        /* 5. Kohya underscore prefixes: lora_unet_* / lora_transformer_*. */
        std::string ustem;
        if (starts_with(stem, "lora_unet_")) {
            ustem = stem.substr(10u);
        } else if (starts_with(stem, "lora_transformer_")) {
            ustem = stem.substr(17u);
        }
        if (!ustem.empty()) {
            auto uit = underscore_to_base.find(ustem);
            if (uit != underscore_to_base.end()) {
                const auto& info = base_tensors.at(uit->second);
                if (info.shape.size() == 2 && info.shape[0] > 0 && info.shape[1] > 0) {
                    out.base_key = uit->second;
                    out.row_offset = 0;
                    out.row_len = info.shape[0];
                    return true;
                }
            }
            static const char* const kUSplit[2][3] = {
                {"_q_proj", "_k_proj", "_v_proj"},
                {"_to_q",   "_to_k",   "_to_v"},
            };
            for (int g = 0; g < 2; ++g) {
                for (int i = 0; i < 3; ++i) {
                    if (ends_with(ustem, kUSplit[g][i])) {
                        std::string uqkv = ustem.substr(0, ustem.size() - std::strlen(kUSplit[g][i])) + "_qkv";
                        auto qit = underscore_to_base.find(uqkv);
                        if (qit != underscore_to_base.end()) {
                            const auto& info = base_tensors.at(qit->second);
                            if (info.shape.size() == 2 && info.shape[0] > 0 && (info.shape[0] % 3) == 0) {
                                int64_t third = info.shape[0] / 3;
                                out.base_key = qit->second;
                                out.row_offset = static_cast<int64_t>(i) * third;
                                out.row_len = third;
                                return true;
                            }
                        }
                    }
                }
            }
            if (parse_block_index_suffix(ustem, "transformer_blocks_", '_', bidx, rest)) {
                if (resolve_diffusers_double(bidx, rest, true, out)) return true;
            }
            if (parse_block_index_suffix(ustem, "single_transformer_blocks_", '_', bidx, rest)) {
                if (resolve_diffusers_single(bidx, rest, true, out)) return true;
            }
            for (const auto& kv : kTopAliases) {
                if (ustem == dots_to_underscores(kv.first) && lookup_full(kv.second, out)) return true;
            }
            /* 5b. Qwen-Image-2.1 Kohya underscore fallback (incl. diffusion_model_ infix). */
            if (resolve_qwen(ustem, out)) return true;
        }
        return false;
    }
};

struct LoraDeltaEntry {
    size_t file_idx = 0;
    std::string down_key;
    std::string up_key;
    float scale = 0.0f;       /* strength * (alpha / rank) */
    int64_t rank = 0;
    int64_t row_offset = 0;
    int64_t row_len = 0;
};

static int32_t open_and_map_loras(
    const OpenStFile& base,
    const char* const* lora_paths,
    const float* lora_strengths,
    int32_t lora_count,
    std::vector<std::unique_ptr<OpenStFile>>& lora_files,
    std::unordered_map<std::string, std::vector<LoraDeltaEntry>>& mapped,
    std::vector<std::string>& unmapped,
    int32_t& mapped_total,
    char* err,
    size_t err_cap)
{
    BaseKeyIndex index(base.tensors);
    std::unordered_map<std::string, size_t> path_to_idx;
    mapped_total = 0;

    for (int32_t i = 0; i < lora_count; ++i) {
        if (!lora_paths[i] || !lora_paths[i][0]) {
            set_err(err, err_cap, "lora_paths[%d] is null or empty", i);
            return FDIT_LORA_ERR_INVALID_ARG;
        }
        float strength = lora_strengths ? lora_strengths[i] : 1.0f;
        if (!std::isfinite(strength)) {
            set_err(err, err_cap, "lora_strengths[%d] is not finite", i);
            return FDIT_LORA_ERR_INVALID_ARG;
        }
        if (strength == 0.0f) continue;

        size_t fidx = 0;
        std::string pstr(lora_paths[i]);
        auto pit = path_to_idx.find(pstr);
        if (pit != path_to_idx.end()) {
            fidx = pit->second;
        } else {
            auto nf = std::make_unique<OpenStFile>();
            int32_t orc = nf->open(lora_paths[i], err, err_cap);
            if (orc != FDIT_LORA_OK) {
                return orc;
            }
            fidx = lora_files.size();
            lora_files.push_back(std::move(nf));
            path_to_idx.emplace(pstr, fidx);
        }
        const OpenStFile& lf = *lora_files[fidx];

        std::vector<std::string> down_keys;
        for (const auto& kv : lf.tensors) {
            if (!validate_tensor_bytes(kv.second)) {
                set_err(err, err_cap, "corrupt tensor size in LoRA %s: %s",
                        basename_of(lf.path).c_str(), kv.first.c_str());
                return FDIT_LORA_ERR_PARSE;
            }
            if (ends_with(kv.first, ".lora_down.weight") || ends_with(kv.first, ".lora_A.weight")) {
                down_keys.push_back(kv.first);
            }
        }
        std::sort(down_keys.begin(), down_keys.end());

        for (const std::string& dk : down_keys) {
            const bool is_kohya = ends_with(dk, ".lora_down.weight");
            const size_t suf_len = is_kohya ? 17u : 14u;
            std::string lpref = dk.substr(0, dk.size() - suf_len);
            std::string uk = lpref + (is_kohya ? ".lora_up.weight" : ".lora_B.weight");
            auto uit = lf.tensors.find(uk);
            if (uit == lf.tensors.end()) {
                set_err(err, err_cap, "missing paired up weight for %s in %s",
                        dk.c_str(), basename_of(lf.path).c_str());
                return FDIT_LORA_ERR_PARSE;
            }
            const fdit::StTensorInfo& a_info = lf.tensors.at(dk);
            const fdit::StTensorInfo& b_info = uit->second;
            if (!is_supported_float_dtype(a_info.dtype) || !is_supported_float_dtype(b_info.dtype)) {
                set_err(err, err_cap, "unsupported LoRA dtype (%s/%s) for %s",
                        a_info.dtype.c_str(), b_info.dtype.c_str(), lpref.c_str());
                return FDIT_LORA_ERR_PARSE;
            }
            if (a_info.shape.size() != 2 || b_info.shape.size() != 2 ||
                a_info.shape[0] <= 0 || a_info.shape[1] <= 0 ||
                b_info.shape[0] <= 0 || b_info.shape[1] != a_info.shape[0]) {
                set_err(err, err_cap, "invalid LoRA rank/shape for %s", lpref.c_str());
                return FDIT_LORA_ERR_SHAPE;
            }

            ResolvedTarget tgt;
            if (!index.resolve(lpref, tgt)) {
                unmapped.push_back(basename_of(lf.path) + ":" + lpref);
                continue;
            }

            const fdit::StTensorInfo& w_info = base.tensors.at(tgt.base_key);
            if (w_info.dtype != "I8" && !is_supported_float_dtype(w_info.dtype)) {
                set_err(err, err_cap, "unsupported base weight dtype %s for %s",
                        w_info.dtype.c_str(), tgt.base_key.c_str());
                return FDIT_LORA_ERR_PARSE;
            }
            if (w_info.shape.size() != 2 ||
                a_info.shape[1] != w_info.shape[1] ||
                b_info.shape[0] != tgt.row_len ||
                tgt.row_offset < 0 || tgt.row_len <= 0 ||
                tgt.row_offset + tgt.row_len > w_info.shape[0]) {
                set_err(err, err_cap,
                        "shape mismatch for %s -> %s (A=[%lld,%lld] B=[%lld,%lld] base=[%lld,%lld] slice=[%lld,+%lld])",
                        lpref.c_str(), tgt.base_key.c_str(),
                        static_cast<long long>(a_info.shape[0]), static_cast<long long>(a_info.shape[1]),
                        static_cast<long long>(b_info.shape[0]), static_cast<long long>(b_info.shape[1]),
                        static_cast<long long>(w_info.shape[0]), static_cast<long long>(w_info.shape[1]),
                        static_cast<long long>(tgt.row_offset), static_cast<long long>(tgt.row_len));
                return FDIT_LORA_ERR_SHAPE;
            }

            int64_t rank = a_info.shape[0];
            float alpha = static_cast<float>(rank);
            std::string ak = lpref + ".alpha";
            auto ait = lf.tensors.find(ak);
            if (ait != lf.tensors.end()) {
                if (!read_scalar_f32(lf.ptr_of(ait->second), ait->second, alpha)) {
                    set_err(err, err_cap, "invalid alpha scalar for %s", lpref.c_str());
                    return FDIT_LORA_ERR_PARSE;
                }
            }
            float eff_scale = strength * (alpha / static_cast<float>(rank));
            if (!std::isfinite(eff_scale)) {
                set_err(err, err_cap, "non-finite effective LoRA scale for %s", lpref.c_str());
                return FDIT_LORA_ERR_INVALID_ARG;
            }

            LoraDeltaEntry entry;
            entry.file_idx = fidx;
            entry.down_key = dk;
            entry.up_key = uk;
            entry.scale = eff_scale;
            entry.rank = rank;
            entry.row_offset = tgt.row_offset;
            entry.row_len = tgt.row_len;
            mapped[tgt.base_key].push_back(std::move(entry));
            ++mapped_total;
        }
    }
    return FDIT_LORA_OK;
}

/* ---- RAII CUDA + cuBLASLt Context (double-buffered, strict VRAM tracking) ---- */

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
};

class GpuFoldCtx {
public:
    GpuFoldCtx() = default;
    GpuFoldCtx(const GpuFoldCtx&) = delete;
    GpuFoldCtx& operator=(const GpuFoldCtx&) = delete;

    ~GpuFoldCtx() { destroy(); }

    bool init(size_t tile_bytes, char* err, size_t err_cap) {
        destroy();
        tile_floats_ = tile_bytes / sizeof(float);
        if (tile_floats_ == 0) tile_floats_ = 1024u * 1024u;
        const size_t tb = tile_floats_ * sizeof(float);

        cudaError_t ce = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaStreamCreateWithFlags failed: %s", cudaGetErrorString(ce));
            destroy();
            return false;
        }
        cublasStatus_t cs = cublasLtCreate(&lt_);
        if (cs != CUBLAS_STATUS_SUCCESS) {
            set_err(err, err_cap, "cublasLtCreate failed (status=%d)", static_cast<int>(cs));
            destroy();
            return false;
        }
        if (!alloc_dev(d_ws_, kLtWorkspaceBytes, err, err_cap)) { destroy(); return false; }
        for (int s = 0; s < 2; ++s) {
            if (!alloc_dev(d_delta_[s], tb, err, err_cap)) { destroy(); return false; }
            ce = cudaHostAlloc(reinterpret_cast<void**>(&h_delta_[s]), tb, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                set_err(err, err_cap, "cudaHostAlloc(h_delta) failed: %s", cudaGetErrorString(ce));
                destroy();
                return false;
            }
            ce = cudaEventCreateWithFlags(&d2h_done_[s], cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                set_err(err, err_cap, "cudaEventCreateWithFlags failed: %s", cudaGetErrorString(ce));
                destroy();
                return false;
            }
        }
        return true;
    }

    void destroy() {
        if (stream_) {
            (void)cudaStreamSynchronize(stream_);
        }
        algo_cache_.clear();
        release_a_cache();
        for (int s = 0; s < 2; ++s) {
            if (d2h_done_[s]) { (void)cudaEventDestroy(d2h_done_[s]); d2h_done_[s] = nullptr; }
            if (h_delta_[s]) { (void)cudaFreeHost(h_delta_[s]); h_delta_[s] = nullptr; }
            if (h_b_[s]) { (void)cudaFreeHost(h_b_[s]); h_b_[s] = nullptr; h_b_bytes_[s] = 0; }
            free_dev(d_delta_[s]);
            free_dev(d_b_[s]);
        }
        free_dev(d_a_tmp_);
        free_dev(d_a_bf16_);
        free_dev(d_ws_);
        if (lt_) { (void)cublasLtDestroy(lt_); lt_ = nullptr; }
        if (stream_) { (void)cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    size_t tile_bytes() const { return tile_floats_ * sizeof(float); }
    size_t tile_floats() const { return tile_floats_; }
    size_t peak_vram_bytes() const { return peak_vram_; }
    float* host_delta_f32(int slot) const { return h_delta_[slot]; }
    uint16_t* host_delta_bf16(int slot) const { return reinterpret_cast<uint16_t*>(h_delta_[slot]); }

    /* Rotate A [rank, K] in exact FP32 (fdit_fwht256_f32), then convert to BF16 for Tensor Core GEMM. */
    bool prepare_a_bf16_on_device(
        const float* h_a,
        int64_t rank,
        int64_t K,
        bool convrot,
        int32_t gsize,
        void*& out_d_a_bf16,
        char* err,
        size_t err_cap)
    {
        const size_t elems = static_cast<size_t>(rank) * static_cast<size_t>(K);
        const size_t f32_bytes = elems * sizeof(float);
        const size_t bf16_bytes = elems * sizeof(uint16_t);
        std::vector<float> rot_h(h_a, h_a + elems);
        if (convrot) {
            if (gsize == 256) {
                if (!ensure_dev(d_a_tmp_, f32_bytes, err, err_cap)) return false;
                cudaError_t ce = cudaMemcpyAsync(d_a_tmp_.ptr, rot_h.data(), f32_bytes,
                                                 cudaMemcpyHostToDevice, stream_);
                if (ce != cudaSuccess) {
                    set_err(err, err_cap, "cudaMemcpyAsync(A f32) failed: %s", cudaGetErrorString(ce));
                    return false;
                }
                ce = fdit_fwht256_f32(static_cast<const float*>(d_a_tmp_.ptr),
                                      static_cast<float*>(d_a_tmp_.ptr),
                                      static_cast<int32_t>(rank),
                                      static_cast<int32_t>(K), stream_);
                if (ce != cudaSuccess) {
                    set_err(err, err_cap, "fdit_fwht256_f32 failed: %s", cudaGetErrorString(ce));
                    return false;
                }
                ce = cudaMemcpyAsync(rot_h.data(), d_a_tmp_.ptr, f32_bytes,
                                     cudaMemcpyDeviceToHost, stream_);
                if (ce != cudaSuccess || (ce = cudaStreamSynchronize(stream_)) != cudaSuccess) {
                    set_err(err, err_cap, "D2H rotated A failed: %s", cudaGetErrorString(ce));
                    return false;
                }
            } else {
                fwht_regular_radix4_cpu(rot_h.data(), rank, K, gsize);
            }
        }
        std::vector<uint16_t> a_bf16(elems);
        for (size_t i = 0; i < elems; ++i) a_bf16[i] = f32_to_bf16_rne(rot_h[i]);

        if (!ensure_dev(d_a_bf16_, bf16_bytes, err, err_cap)) {
            return false;
        }
        cudaError_t ce = cudaMemcpyAsync(d_a_bf16_.ptr, a_bf16.data(), bf16_bytes,
                                         cudaMemcpyHostToDevice, stream_);
        if (ce != cudaSuccess || (ce = cudaStreamSynchronize(stream_)) != cudaSuccess) {
            set_err(err, err_cap, "H2D A_bf16 failed: %s", cudaGetErrorString(ce));
            return false;
        }
        out_d_a_bf16 = d_a_bf16_.ptr;
        return true;
    }

    /* Fast single-LoRA BF16 Tensor Core GEMM (FP32 accumulate, BF16 output -> 2x smaller PCIe D2H!). */
    bool launch_bf16_gemm_tile(
        int slot,
        const uint8_t* b_src_bf16,
        int64_t tm,
        int64_t rank,
        int64_t K,
        const void* d_a_bf16,
        float alpha,
        char* err,
        size_t err_cap)
    {
        const size_t b_bytes = static_cast<size_t>(tm) * static_cast<size_t>(rank) * sizeof(uint16_t);
        if (!ensure_dev(d_b_[slot], b_bytes, err, err_cap)) return false;
        if (!ensure_pinned_b(slot, b_bytes, err, err_cap)) return false;
        std::memcpy(h_b_[slot], b_src_bf16, b_bytes);
        cudaError_t ce = cudaMemcpyAsync(d_b_[slot].ptr, h_b_[slot], b_bytes,
                                         cudaMemcpyHostToDevice, stream_);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaMemcpyAsync(B bf16) failed: %s", cudaGetErrorString(ce));
            return false;
        }
        return run_lt_matmul(slot, CUDA_R_16BF, tm, rank, K, d_a_bf16, alpha, 0.0f, err, err_cap);
    }

    void release_a_cache() {
        for (auto& buf : d_a_cache_) free_dev(buf);
        d_a_cache_.clear();
        a_cache_bytes_ = 0;
    }

    /* Prepare rotated A_eff[rank, K] on device (cached when total <= kMaxCachedABytes). */
    bool prepare_a_on_device(
        const float* h_a,
        int64_t rank,
        int64_t K,
        bool convrot,
        int32_t gsize,
        bool allow_cache,
        float*& out_d_a,
        char* err,
        size_t err_cap)
    {
        const size_t nbytes = static_cast<size_t>(rank) * static_cast<size_t>(K) * sizeof(float);
        GpuBuf* target = nullptr;
        if (allow_cache && a_cache_bytes_ + nbytes <= kMaxCachedABytes) {
            d_a_cache_.emplace_back();
            if (!alloc_dev(d_a_cache_.back(), nbytes, err, err_cap)) {
                d_a_cache_.pop_back();
                return false;
            }
            a_cache_bytes_ += nbytes;
            target = &d_a_cache_.back();
        } else {
            if (!ensure_dev(d_a_tmp_, nbytes, err, err_cap)) return false;
            target = &d_a_tmp_;
        }

        float* dptr = static_cast<float*>(target->ptr);
        if (convrot && gsize != 256) {
            std::vector<float> tmp(h_a, h_a + static_cast<size_t>(rank * K));
            fwht_regular_radix4_cpu(tmp.data(), rank, K, gsize);
            cudaError_t ce = cudaMemcpyAsync(dptr, tmp.data(), nbytes, cudaMemcpyHostToDevice, stream_);
            if (ce != cudaSuccess) {
                set_err(err, err_cap, "cudaMemcpyAsync(A cpu-rot) failed: %s", cudaGetErrorString(ce));
                return false;
            }
            ce = cudaStreamSynchronize(stream_);
            if (ce != cudaSuccess) {
                set_err(err, err_cap, "cudaStreamSynchronize(A) failed: %s", cudaGetErrorString(ce));
                return false;
            }
        } else {
            cudaError_t ce = cudaMemcpyAsync(dptr, h_a, nbytes, cudaMemcpyHostToDevice, stream_);
            if (ce != cudaSuccess) {
                set_err(err, err_cap, "cudaMemcpyAsync(A) failed: %s", cudaGetErrorString(ce));
                return false;
            }
            if (convrot) {
                ce = fdit_fwht256_f32(dptr, dptr, static_cast<int32_t>(rank),
                                      static_cast<int32_t>(K), stream_);
                if (ce != cudaSuccess) {
                    set_err(err, err_cap, "fdit_fwht256_f32 failed: %s", cudaGetErrorString(ce));
                    return false;
                }
            }
        }
        out_d_a = dptr;
        return true;
    }

    /* Ensure pinned host B staging buffer for `slot` holds at least `nbytes` (non-overlapping multi-LoRA). */
    bool reserve_pinned_b(int slot, size_t nbytes, char* err, size_t err_cap) {
        return ensure_pinned_b(slot, nbytes, err, err_cap);
    }

    /* Accumulate row-major D[tm, K] = alpha * B_host[tm, rank] @ d_a[rank, K] + beta * D[tm, K].
     * Caller provides non-overlapping `h_b_byte_off` within slot's pinned buffer so multi-LoRA
     * tiles never overwrite an in-flight async H2D copy. */
    bool launch_sgemm_tile(
        int slot,
        size_t h_b_byte_off,
        const uint8_t* b_src_raw,
        const std::string& b_dtype,
        int64_t tm,
        int64_t rank,
        int64_t K,
        const float* d_a,
        float alpha,
        float beta,
        char* err,
        size_t err_cap)
    {
        const size_t b_elems = static_cast<size_t>(tm) * static_cast<size_t>(rank);
        const size_t b_bytes = b_elems * sizeof(float);
        if (!ensure_dev(d_b_[slot], b_bytes, err, err_cap)) return false;
        if (h_b_byte_off + b_bytes > h_b_bytes_[slot]) {
            if (!ensure_pinned_b(slot, h_b_byte_off + b_bytes, err, err_cap)) return false;
        }

        float* h_b_dst = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(h_b_[slot]) + h_b_byte_off);
        convert_to_f32(b_src_raw, b_dtype, b_elems, h_b_dst);
        cudaError_t ce = cudaMemcpyAsync(d_b_[slot].ptr, h_b_dst, b_bytes,
                                         cudaMemcpyHostToDevice, stream_);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaMemcpyAsync(B tile) failed: %s", cudaGetErrorString(ce));
            return false;
        }

        return run_lt_matmul(slot, CUDA_R_32F, tm, rank, K, d_a, alpha, beta, err, err_cap);
    }

    bool enqueue_d2h_bytes(int slot, size_t n_bytes, char* err, size_t err_cap) {
        cudaError_t ce = cudaMemcpyAsync(h_delta_[slot], d_delta_[slot].ptr, n_bytes,
                                         cudaMemcpyDeviceToHost, stream_);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaMemcpyAsync(D2H delta) failed: %s", cudaGetErrorString(ce));
            return false;
        }
        ce = cudaEventRecord(d2h_done_[slot], stream_);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaEventRecord(D2H) failed: %s", cudaGetErrorString(ce));
            return false;
        }
        return true;
    }

    bool enqueue_d2h(int slot, size_t n_floats, char* err, size_t err_cap) {
        return enqueue_d2h_bytes(slot, n_floats * sizeof(float), err, err_cap);
    }

    bool wait_d2h(int slot, char* err, size_t err_cap) {
        cudaError_t ce = cudaEventSynchronize(d2h_done_[slot]);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaEventSynchronize(D2H) failed: %s", cudaGetErrorString(ce));
            return false;
        }
        return true;
    }

    bool sync_stream(char* err, size_t err_cap) {
        cudaError_t ce = cudaStreamSynchronize(stream_);
        if (ce != cudaSuccess) {
            set_err(err, err_cap, "cudaStreamSynchronize failed: %s", cudaGetErrorString(ce));
            return false;
        }
        return true;
    }

private:
    struct CachedAlgo {
        bool valid = false;
        cublasLtMatmulAlgo_t algo{};
    };

    bool run_lt_matmul(
        int slot,
        cudaDataType_t dtype,
        int64_t tm,
        int64_t rank,
        int64_t K,
        const void* d_a,
        float alpha,
        float beta,
        char* err,
        size_t err_cap)
    {
        /* Row-major D[tm, K] = B[tm, r] @ A[r, K] <=> Col-major D_cm[K, tm] = A_cm[K, r] @ B_cm[r, tm]. */
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t lay_a = nullptr;
        cublasLtMatrixLayout_t lay_b = nullptr;
        cublasLtMatrixLayout_t lay_c = nullptr;
        auto cleanup = [&]() {
            if (lay_c) (void)cublasLtMatrixLayoutDestroy(lay_c);
            if (lay_b) (void)cublasLtMatrixLayoutDestroy(lay_b);
            if (lay_a) (void)cublasLtMatrixLayoutDestroy(lay_a);
            if (op_desc) (void)cublasLtMatmulDescDestroy(op_desc);
        };

        cublasOperation_t op_n = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            set_err(err, err_cap, "cublasLtMatmulDescCreate/SetAttribute failed");
            return false;
        }
        const uint64_t ku = static_cast<uint64_t>(K);
        const uint64_t ru = static_cast<uint64_t>(rank);
        const uint64_t tmu = static_cast<uint64_t>(tm);
        if (cublasLtMatrixLayoutCreate(&lay_a, dtype, ku, ru, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lay_b, dtype, ru, tmu, rank) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lay_c, dtype, ku, tmu, K) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            set_err(err, err_cap, "cublasLtMatrixLayoutCreate failed");
            return false;
        }

        const uint64_t key = ((dtype == CUDA_R_16BF ? 1ULL : 0ULL) << 63) ^
                             (ku << 36) ^ (ru << 20) ^ tmu;
        auto it = algo_cache_.find(key);
        if (it == algo_cache_.end()) {
            CachedAlgo ca{};
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                size_t ws_sz = d_ws_.bytes;
                (void)cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
                cublasLtMatmulHeuristicResult_t heur{};
                int n_ret = 0;
                if (cublasLtMatmulAlgoGetHeuristic(lt_, op_desc, lay_a, lay_b, lay_c, lay_c,
                                                   pref, 1, &heur, &n_ret) == CUBLAS_STATUS_SUCCESS &&
                    n_ret > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
                    ca.valid = true;
                    ca.algo = heur.algo;
                }
                (void)cublasLtMatmulPreferenceDestroy(pref);
            }
            it = algo_cache_.emplace(key, ca).first;
        }
        const cublasLtMatmulAlgo_t* algo_ptr = it->second.valid ? &it->second.algo : nullptr;
        cublasStatus_t cs = cublasLtMatmul(
            lt_, op_desc, &alpha,
            d_a, lay_a,
            d_b_[slot].ptr, lay_b,
            &beta,
            d_delta_[slot].ptr, lay_c,
            d_delta_[slot].ptr, lay_c,
            algo_ptr,
            d_ws_.ptr, d_ws_.bytes,
            stream_);
        cleanup();
        if (cs != CUBLAS_STATUS_SUCCESS) {
            set_err(err, err_cap, "cublasLtMatmul failed (dtype=%d status=%d)",
                    static_cast<int>(dtype), static_cast<int>(cs));
            return false;
        }
        return true;
    }

    bool alloc_dev(GpuBuf& b, size_t nbytes, char* err, size_t err_cap) {
        free_dev(b);
        if (nbytes == 0) return true;
        cudaError_t ce = cudaMalloc(&b.ptr, nbytes);
        if (ce != cudaSuccess) {
            b.ptr = nullptr;
            set_err(err, err_cap, "cudaMalloc(%zu B) failed: %s", nbytes, cudaGetErrorString(ce));
            return false;
        }
        b.bytes = nbytes;
        cur_vram_ += nbytes;
        if (cur_vram_ > peak_vram_) peak_vram_ = cur_vram_;
        return true;
    }

    void free_dev(GpuBuf& b) {
        if (b.ptr) {
            (void)cudaFree(b.ptr);
            cur_vram_ -= b.bytes;
            b.ptr = nullptr;
            b.bytes = 0;
        }
    }

    bool ensure_dev(GpuBuf& b, size_t nbytes, char* err, size_t err_cap) {
        if (b.bytes >= nbytes) return true;
        if (stream_) (void)cudaStreamSynchronize(stream_);
        return alloc_dev(b, nbytes, err, err_cap);
    }

    bool ensure_pinned_b(int slot, size_t nbytes, char* err, size_t err_cap) {
        if (h_b_bytes_[slot] >= nbytes) return true;
        if (stream_) (void)cudaStreamSynchronize(stream_);
        if (h_b_[slot]) {
            (void)cudaFreeHost(h_b_[slot]);
            h_b_[slot] = nullptr;
            h_b_bytes_[slot] = 0;
        }
        cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h_b_[slot]), nbytes, cudaHostAllocDefault);
        if (ce != cudaSuccess) {
            h_b_[slot] = nullptr;
            set_err(err, err_cap, "cudaHostAlloc(h_b) failed: %s", cudaGetErrorString(ce));
            return false;
        }
        h_b_bytes_[slot] = nbytes;
        return true;
    }

    cudaStream_t stream_ = nullptr;
    cublasLtHandle_t lt_ = nullptr;
    GpuBuf d_ws_{};
    GpuBuf d_delta_[2]{};
    GpuBuf d_b_[2]{};
    GpuBuf d_a_tmp_{};
    GpuBuf d_a_bf16_{};
    std::vector<GpuBuf> d_a_cache_;
    float* h_delta_[2] = {nullptr, nullptr};
    float* h_b_[2] = {nullptr, nullptr};
    size_t h_b_bytes_[2] = {0, 0};
    cudaEvent_t d2h_done_[2] = {nullptr, nullptr};
    std::unordered_map<uint64_t, CachedAlgo> algo_cache_;
    size_t tile_floats_ = 0;
    size_t a_cache_bytes_ = 0;
    size_t cur_vram_ = 0;
    size_t peak_vram_ = 0;
};

/* ---- Row-segment planning (splits tiles cleanly at split-qkv boundaries) ---- */

struct RowTile {
    int64_t r0 = 0;
    int64_t r1 = 0;
    std::vector<size_t> active_entries;
};

static std::vector<RowTile> build_row_tiles(
    int64_t M,
    int64_t max_tile_rows,
    const std::vector<LoraDeltaEntry>& entries)
{
    std::vector<int64_t> bounds;
    bounds.reserve(entries.size() * 2u + 2u);
    bounds.push_back(0);
    bounds.push_back(M);
    for (const auto& e : entries) {
        bounds.push_back(e.row_offset);
        bounds.push_back(e.row_offset + e.row_len);
    }
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

    std::vector<RowTile> tiles;
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        int64_t s0 = bounds[i];
        int64_t s1 = bounds[i + 1];
        if (s1 <= s0) continue;
        std::vector<size_t> act;
        for (size_t ei = 0; ei < entries.size(); ++ei) {
            if (entries[ei].row_offset <= s0 && entries[ei].row_offset + entries[ei].row_len >= s1) {
                act.push_back(ei);
            }
        }
        if (act.empty()) {
            /* Untouched segment: keep single range for fast passthrough (or split for tensorwise). */
            tiles.push_back(RowTile{s0, s1, {}});
        } else {
            for (int64_t r = s0; r < s1; r += max_tile_rows) {
                int64_t r_end = (std::min)(r + max_tile_rows, s1);
                tiles.push_back(RowTile{r, r_end, act});
            }
        }
    }
    return tiles;
}

/* ---- Metric accumulators for per-layer cosine / Frobenius error ---- */

struct LayerMetrics {
    double dot = 0.0;
    double nw2 = 0.0;
    double nr2 = 0.0;
    double nd2 = 0.0;
    double delta2 = 0.0;
    double base2 = 0.0;

    void add(const LayerMetrics& o) {
        dot += o.dot;
        nw2 += o.nw2;
        nr2 += o.nr2;
        nd2 += o.nd2;
        delta2 += o.delta2;
        base2 += o.base2;
    }
};

static inline int8_t clamp_q_f32(float v) {
    if (!std::isfinite(v)) return 0;
    if (v > 127.0f) return 127;
    if (v < -127.0f) return -127;
    return static_cast<int8_t>(static_cast<int>(v));
}

/* Inline exact clamp(floor(s + u), -127, 127) with zero libm floorf@PLT calls on SSE2. */
static inline int8_t quant_stochastic_fast(float s, float u) {
    if (!(s >= -127.0f && s <= 127.0f)) {
        return clamp_q_f32(std::floor(s + u));
    }
    float x = s + u; /* finite in [-127, 128) */
    int qi = static_cast<int>(x);
    if (static_cast<float>(qi) > x) --qi;
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return static_cast<int8_t>(qi);
}

/* Inline exact IEEE-754 round-to-nearest-even clamped to [-127, 127] (zero libm PLT calls). */
static inline int8_t quant_rtn_fast(float s) {
    if (!(s > -127.5f && s < 127.5f)) {
        return std::isfinite(s) ? (s > 0.0f ? int8_t(127) : int8_t(-127)) : int8_t(0);
    }
    if (s >= 0.0f) {
        int qi = static_cast<int>(s + 0.5f);
        float d = static_cast<float>(qi) - s;
        if (d > 0.5f || (d == 0.5f && (qi & 1) != 0)) --qi;
        return static_cast<int8_t>(qi > 127 ? 127 : qi);
    }
    int qi = static_cast<int>(s - 0.5f);
    float d = s - static_cast<float>(qi);
    if (d > 0.5f || (d == 0.5f && (qi & 1) != 0)) ++qi;
    return static_cast<int8_t>(qi < -127 ? -127 : qi);
}

/* Compute CPU SGEMM delta tile [tm, K] = sum_{ei in active} scale * B[r0..r1, r] @ A_eff[r, K]. */
static void compute_delta_tile_cpu(
    ThreadPool& pool,
    const std::vector<std::unique_ptr<OpenStFile>>& lora_files,
    const std::vector<LoraDeltaEntry>& entries,
    const std::vector<std::vector<float>>& cpu_a_eff,
    const RowTile& tile,
    int64_t K,
    float* out_delta)
{
    const int64_t tm = tile.r1 - tile.r0;
    pool.parallel_rows(tm, [&](int /*tid*/, int64_t lo, int64_t hi) {
        std::memset(out_delta + lo * K, 0, static_cast<size_t>((hi - lo) * K) * sizeof(float));
        std::vector<float> b_row;
        for (size_t ei : tile.active_entries) {
            const LoraDeltaEntry& e = entries[ei];
            const OpenStFile& lf = *lora_files[e.file_idx];
            const fdit::StTensorInfo& bi = lf.tensors.at(e.up_key);
            const size_t b_eb = static_cast<size_t>(dtype_elem_bytes(bi.dtype));
            const uint8_t* b_base = lf.ptr_of(bi);
            const float* a_mat = cpu_a_eff[ei].data();
            const int64_t rank = e.rank;
            const float s = e.scale;
            b_row.resize(static_cast<size_t>(rank));

            for (int64_t r = lo; r < hi; ++r) {
                const int64_t local_row = (tile.r0 + r) - e.row_offset;
                const uint8_t* brow_raw = b_base + static_cast<size_t>(local_row * rank) * b_eb;
                convert_to_f32(brow_raw, bi.dtype, static_cast<size_t>(rank), b_row.data());
                float* drow = out_delta + r * K;
                for (int64_t p = 0; p < rank; ++p) {
                    const float bp = b_row[static_cast<size_t>(p)] * s;
                    if (bp == 0.0f) continue;
                    const float* arow = a_mat + p * K;
                    for (int64_t c = 0; c < K; ++c) {
                        drow[c] += bp * arow[c];
                    }
                }
            }
        }
    });
}

/* Prepare GPU rotated A matrices (or CPU fallback A_eff vectors) for one weight tensor. */
static bool prepare_layer_a(
    GpuFoldCtx* gpu,
    const std::vector<std::unique_ptr<OpenStFile>>& lora_files,
    const std::vector<LoraDeltaEntry>& entries,
    int64_t K,
    bool convrot,
    int32_t gsize,
    std::vector<float*>& d_a_ptrs,
    std::vector<std::vector<float>>& h_a_bufs,
    char* err,
    size_t err_cap)
{
    d_a_ptrs.assign(entries.size(), nullptr);
    h_a_bufs.resize(entries.size());
    if (gpu) gpu->release_a_cache();

    uint64_t total_a_bytes_u64 = 0;
    const uint64_t k_u64 = static_cast<uint64_t>(K);
    const uint64_t max_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
    for (const auto& e : entries) {
        uint64_t elems = 0;
        uint64_t bytes = 0;
        if (e.rank < 0 || K < 0 ||
            !mul_u64_checked(static_cast<uint64_t>(e.rank), k_u64, elems) ||
            !mul_u64_checked(elems, sizeof(float), bytes) ||
            elems > max_sz ||
            !add_u64_checked(total_a_bytes_u64, bytes, total_a_bytes_u64)) {
            set_err(err, err_cap, "LoRA A matrix byte size overflow");
            return false;
        }
    }
    const bool cache_all_gpu = (gpu != nullptr) && (total_a_bytes_u64 <= static_cast<uint64_t>(kMaxCachedABytes));

    for (size_t ei = 0; ei < entries.size(); ++ei) {
        const LoraDeltaEntry& e = entries[ei];
        const OpenStFile& lf = *lora_files[e.file_idx];
        const fdit::StTensorInfo& ai = lf.tensors.at(e.down_key);
        const size_t n = static_cast<size_t>(e.rank) * static_cast<size_t>(K);
        h_a_bufs[ei].resize(n);
        convert_to_f32(lf.ptr_of(ai), ai.dtype, n, h_a_bufs[ei].data());
        if (gpu && cache_all_gpu) {
            if (!gpu->prepare_a_on_device(h_a_bufs[ei].data(), e.rank, K, convrot, gsize,
                                          true, d_a_ptrs[ei], err, err_cap)) {
                return false;
            }
        } else if (!gpu && convrot) {
            fwht_regular_radix4_cpu(h_a_bufs[ei].data(), e.rank, K, gsize);
        }
    }
    if (gpu && cache_all_gpu) {
        /* Drain async H2D from pageable h_a_bufs before releasing host copies. */
        if (!gpu->sync_stream(err, err_cap)) return false;
        h_a_bufs.clear();
    }
    return true;
}

static bool launch_gpu_tile(
    GpuFoldCtx& gpu,
    int slot,
    const std::vector<std::unique_ptr<OpenStFile>>& lora_files,
    const std::vector<LoraDeltaEntry>& entries,
    const std::vector<float*>& d_a_ptrs,
    const std::vector<std::vector<float>>& h_a_bufs,
    const RowTile& tile,
    int64_t K,
    bool convrot,
    int32_t gsize,
    char* err,
    size_t err_cap)
{
    const int64_t tm = tile.r1 - tile.r0;
    uint64_t total_b_bytes_u64 = 0;
    const uint64_t max_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
    for (size_t ei : tile.active_entries) {
        uint64_t elems = 0;
        uint64_t bytes = 0;
        if (tm < 0 || entries[ei].rank < 0 ||
            !mul_u64_checked(static_cast<uint64_t>(tm), static_cast<uint64_t>(entries[ei].rank), elems) ||
            !mul_u64_checked(elems, sizeof(float), bytes) ||
            !add_u64_checked(total_b_bytes_u64, bytes, total_b_bytes_u64) ||
            total_b_bytes_u64 > max_sz) {
            set_err(err, err_cap, "LoRA B tile byte size overflow");
            return false;
        }
    }
    const size_t total_b_bytes = static_cast<size_t>(total_b_bytes_u64);
    if (!gpu.reserve_pinned_b(slot, total_b_bytes, err, err_cap)) {
        return false;
    }
    size_t h_b_off = 0;
    for (size_t k = 0; k < tile.active_entries.size(); ++k) {
        size_t ei = tile.active_entries[k];
        const LoraDeltaEntry& e = entries[ei];
        float* d_a = d_a_ptrs[ei];
        if (!d_a) {
            if (!gpu.prepare_a_on_device(h_a_bufs[ei].data(), e.rank, K, convrot, gsize,
                                         false, d_a, err, err_cap)) {
                return false;
            }
        }
        const OpenStFile& lf = *lora_files[e.file_idx];
        const fdit::StTensorInfo& bi = lf.tensors.at(e.up_key);
        const size_t b_eb = static_cast<size_t>(dtype_elem_bytes(bi.dtype));
        const int64_t local_r0 = tile.r0 - e.row_offset;
        const uint8_t* b_ptr = lf.ptr_of(bi) + static_cast<size_t>(local_r0 * e.rank) * b_eb;
        const float beta = (k == 0) ? 0.0f : 1.0f;
        if (!gpu.launch_sgemm_tile(slot, h_b_off, b_ptr, bi.dtype, tm, e.rank, K, d_a,
                                   e.scale, beta, err, err_cap)) {
            return false;
        }
        h_b_off += static_cast<size_t>(tm) * static_cast<size_t>(e.rank) * sizeof(float);
    }
    return gpu.enqueue_d2h(slot, static_cast<size_t>(tm * K), err, err_cap);
}

/* Fold one INT8 base weight tensor, streaming quantized rows straight to writer. */
static int32_t fold_i8_tensor(
    const std::string& key,
    const uint8_t* w_raw_u8,
    int64_t M,
    int64_t K,
    const std::vector<float>& scale_old,
    bool per_row,
    bool convrot,
    int32_t gsize,
    const std::vector<std::unique_ptr<OpenStFile>>& lora_files,
    const std::vector<LoraDeltaEntry>& entries,
    GpuFoldCtx* gpu,
    ThreadPool& pool,
    bool stochastic,
    uint32_t key_seed,
    bool do_verify,
    AtomicFileWriter& writer,
    std::vector<float>& scale_new_out,
    LayerMetrics& metrics_out,
    char* err,
    size_t err_cap)
{
    const int8_t* w_raw = reinterpret_cast<const int8_t*>(w_raw_u8);
    /* Fast BF16 Tensor Core + 2x-smaller PCIe D2H path for single-entry BF16 LoRA tiles
     * (A rotated in exact FP32 via fdit_fwht256_f32; GEMM accumulates in FP32). */
    bool use_bf16_fast = false;
    void* d_a_bf16 = nullptr;
    if (gpu && per_row && entries.size() == 1u && (K % 8) == 0 && (entries[0].rank % 8) == 0 &&
        entries[0].scale != 0.0f) {
        const OpenStFile& lf0 = *lora_files[entries[0].file_idx];
        const auto& ai0 = lf0.tensors.at(entries[0].down_key);
        const auto& bi0 = lf0.tensors.at(entries[0].up_key);
        const size_t a_bf16_bytes = static_cast<size_t>(entries[0].rank) *
                                    static_cast<size_t>(K) * sizeof(uint16_t);
        if (ai0.dtype == "BF16" && bi0.dtype == "BF16" && a_bf16_bytes <= kMaxCachedABytes) {
            gpu->release_a_cache();
            const size_t elems = static_cast<size_t>(entries[0].rank * K);
            std::vector<float> a_f32(elems);
            convert_to_f32(lf0.ptr_of(ai0), ai0.dtype, elems, a_f32.data());
            if (!gpu->prepare_a_bf16_on_device(a_f32.data(), entries[0].rank, K,
                                               convrot, gsize, d_a_bf16, err, err_cap)) {
                return FDIT_LORA_ERR_CUDA;
            }
            use_bf16_fast = true;
        }
    }

    const size_t tile_elems = gpu
                                  ? (use_bf16_fast ? (gpu->tile_bytes() / sizeof(uint16_t))
                                                   : gpu->tile_floats())
                                  : (kDefaultTileBytes / sizeof(float));
    int64_t max_tile_rows = static_cast<int64_t>(tile_elems / static_cast<size_t>(K));
    if (max_tile_rows < 1) {
        set_err(err, err_cap, "tensor %s width K=%lld exceeds max_tile_bytes",
                key.c_str(), static_cast<long long>(K));
        return FDIT_LORA_ERR_OOM;
    }
    if (max_tile_rows > M) max_tile_rows = M;

    std::vector<float*> d_a_ptrs;
    std::vector<std::vector<float>> h_a_bufs;
    if (!use_bf16_fast) {
        if (!prepare_layer_a(gpu, lora_files, entries, K, convrot, gsize,
                             d_a_ptrs, h_a_bufs, err, err_cap)) {
            return FDIT_LORA_ERR_CUDA;
        }
    }

    std::vector<RowTile> tiles = build_row_tiles(M, max_tile_rows, entries);
    std::vector<float> cpu_delta;
    if (!gpu) {
        cpu_delta.resize(static_cast<size_t>(max_tile_rows * K));
    }

    const int n_thr = pool.size();
    std::vector<LayerMetrics> thr_metrics(static_cast<size_t>(n_thr));
    std::vector<std::vector<float>> thr_wrow(static_cast<size_t>(n_thr),
                                             std::vector<float>(static_cast<size_t>(K)));
    std::vector<int8_t> q_tile[2];
    q_tile[0].resize(static_cast<size_t>(max_tile_rows * K));
    if (gpu && per_row) {
        q_tile[1].resize(static_cast<size_t>(max_tile_rows * K));
    }
    metrics_out = LayerMetrics{};

    if (per_row) {
        scale_new_out.resize(static_cast<size_t>(M));

        auto quantize_row_tile = [&](const RowTile& t, const float* delta_f32,
                                     const uint16_t* delta_bf16, int8_t* q_dst) {
            const int64_t tm = t.r1 - t.r0;
            pool.parallel_rows(tm, [&](int tid, int64_t lo, int64_t hi) {
                LayerMetrics lm{};
                std::vector<float>& w_row = thr_wrow[static_cast<size_t>(tid)];
                for (int64_t lr = lo; lr < hi; ++lr) {
                    const int64_t gr = t.r0 + lr;
                    const int8_t* src_row = w_raw + gr * K;
                    const float sc_o = scale_old[static_cast<size_t>(gr)];
                    float amax = 0.0f;

                    if (delta_bf16 != nullptr) {
                        const uint16_t* d_row = delta_bf16 + lr * K;
                        if (do_verify) {
                            double b2 = 0.0, dl2 = 0.0;
                            for (int64_t c = 0; c < K; ++c) {
                                float wb = static_cast<float>(src_row[c]) * sc_o;
                                float dv = bf16_to_f32(d_row[c]);
                                float wr = wb + dv;
                                w_row[static_cast<size_t>(c)] = wr;
                                float aw = std::fabs(wr);
                                if (aw > amax) amax = aw;
                                b2 += static_cast<double>(wb) * static_cast<double>(wb);
                                dl2 += static_cast<double>(dv) * static_cast<double>(dv);
                            }
                            lm.base2 += b2;
                            lm.delta2 += dl2;
                        } else {
                            for (int64_t c = 0; c < K; ++c) {
                                float wr = static_cast<float>(src_row[c]) * sc_o + bf16_to_f32(d_row[c]);
                                w_row[static_cast<size_t>(c)] = wr;
                                float aw = std::fabs(wr);
                                if (aw > amax) amax = aw;
                            }
                        }
                    } else {
                        const float* d_row = delta_f32 + lr * K;
                        if (do_verify) {
                            double b2 = 0.0, dl2 = 0.0;
                            for (int64_t c = 0; c < K; ++c) {
                                float wb = static_cast<float>(src_row[c]) * sc_o;
                                float dv = d_row[c];
                                float wr = wb + dv;
                                w_row[static_cast<size_t>(c)] = wr;
                                float aw = std::fabs(wr);
                                if (aw > amax) amax = aw;
                                b2 += static_cast<double>(wb) * static_cast<double>(wb);
                                dl2 += static_cast<double>(dv) * static_cast<double>(dv);
                            }
                            lm.base2 += b2;
                            lm.delta2 += dl2;
                        } else {
                            for (int64_t c = 0; c < K; ++c) {
                                float wr = static_cast<float>(src_row[c]) * sc_o + d_row[c];
                                w_row[static_cast<size_t>(c)] = wr;
                                float aw = std::fabs(wr);
                                if (aw > amax) amax = aw;
                            }
                        }
                    }

                    float sc_n = amax * (1.0f / 127.0f);
                    if (!(sc_n > 1e-30f)) sc_n = 1e-30f;
                    scale_new_out[static_cast<size_t>(gr)] = sc_n;
                    const float inv_sc = 1.0f / sc_n;
                    int8_t* dst_row = q_dst + lr * K;

                    if (stochastic) {
                        RowRng rng(key_seed, static_cast<uint64_t>(gr));
                        for (int64_t c = 0; c < K; ++c) {
                            dst_row[c] = quant_stochastic_fast(
                                w_row[static_cast<size_t>(c)] * inv_sc, rng.next_f32());
                        }
                    } else {
                        for (int64_t c = 0; c < K; ++c) {
                            dst_row[c] = quant_rtn_fast(w_row[static_cast<size_t>(c)] * inv_sc);
                        }
                    }

                    if (do_verify) {
                        double dot = 0.0, nw2 = 0.0, nr2 = 0.0, nd2 = 0.0;
                        for (int64_t c = 0; c < K; ++c) {
                            double wr = static_cast<double>(w_row[static_cast<size_t>(c)]);
                            double wq = static_cast<double>(dst_row[c]) * static_cast<double>(sc_n);
                            double df = wq - wr;
                            dot += wr * wq;
                            nw2 += wr * wr;
                            nr2 += wq * wq;
                            nd2 += df * df;
                        }
                        lm.dot += dot;
                        lm.nw2 += nw2;
                        lm.nr2 += nr2;
                        lm.nd2 += nd2;
                    }
                }
                if (do_verify) thr_metrics[static_cast<size_t>(tid)].add(lm);
            });
        };

        auto launch_active = [&](int slot, const RowTile& t) -> bool {
            if (use_bf16_fast) {
                const LoraDeltaEntry& e = entries[0];
                const OpenStFile& lf = *lora_files[e.file_idx];
                const fdit::StTensorInfo& bi = lf.tensors.at(e.up_key);
                const int64_t tm = t.r1 - t.r0;
                const int64_t local_r0 = t.r0 - e.row_offset;
                const uint8_t* b_ptr = lf.ptr_of(bi) + static_cast<size_t>(local_r0 * e.rank) * 2u;
                return gpu->launch_bf16_gemm_tile(slot, b_ptr, tm, e.rank, K,
                                                  d_a_bf16, e.scale, err, err_cap) &&
                       gpu->enqueue_d2h_bytes(slot, static_cast<size_t>(tm * K) * sizeof(uint16_t),
                                              err, err_cap);
            }
            return launch_gpu_tile(*gpu, slot, lora_files, entries, d_a_ptrs, h_a_bufs,
                                   t, K, convrot, gsize, err, err_cap);
        };

        /* 3-stage pipeline: GPU GEMM+D2H || multi-thread CPU quant || async disk write. */
        size_t ti = 0;
        while (ti < tiles.size()) {
            if (tiles[ti].active_entries.empty()) {
                const int64_t r0 = tiles[ti].r0;
                const int64_t r1 = tiles[ti].r1;
                for (int64_t r = r0; r < r1; ++r) {
                    scale_new_out[static_cast<size_t>(r)] = scale_old[static_cast<size_t>(r)];
                    if (do_verify) {
                        const float sc_o = scale_old[static_cast<size_t>(r)];
                        const int8_t* src_row = w_raw + r * K;
                        double b2 = 0.0;
                        for (int64_t c = 0; c < K; ++c) {
                            double v = static_cast<double>(src_row[c]) * static_cast<double>(sc_o);
                            b2 += v * v;
                        }
                        thr_metrics[0].base2 += b2;
                        thr_metrics[0].nw2 += b2;
                        thr_metrics[0].nr2 += b2;
                        thr_metrics[0].dot += b2;
                    }
                }
                const size_t nb = static_cast<size_t>((r1 - r0) * K);
                if (!writer.write(w_raw_u8 + static_cast<size_t>(r0 * K), nb, err, err_cap)) {
                    return FDIT_LORA_ERR_IO;
                }
                ++ti;
                continue;
            }

            size_t run_start = ti;
            while (ti < tiles.size() && !tiles[ti].active_entries.empty()) ++ti;
            size_t run_end = ti;

            if (gpu) {
                bool wr_ok = true;
                char wr_err[256] = {};
                std::thread async_wr;
                struct ThreadJoiner {
                    std::thread& t;
                    ~ThreadJoiner() {
                        if (t.joinable()) t.join();
                    }
                } wr_guard{async_wr};
                auto join_wr = [&]() -> bool {
                    if (async_wr.joinable()) async_wr.join();
                    if (!wr_ok) {
                        set_err(err, err_cap, "%s", wr_err);
                        return false;
                    }
                    return true;
                };

                if (!launch_active(0, tiles[run_start])) {
                    return FDIT_LORA_ERR_CUDA;
                }
                for (size_t k = run_start; k < run_end; ++k) {
                    const int cur = static_cast<int>((k - run_start) & 1u);
                    if (k + 1 < run_end) {
                        if (!launch_active(cur ^ 1, tiles[k + 1])) {
                            (void)join_wr();
                            return FDIT_LORA_ERR_CUDA;
                        }
                    }
                    if (!gpu->wait_d2h(cur, err, err_cap)) {
                        (void)join_wr();
                        return FDIT_LORA_ERR_CUDA;
                    }
                    quantize_row_tile(
                        tiles[k],
                        use_bf16_fast ? nullptr : gpu->host_delta_f32(cur),
                        use_bf16_fast ? gpu->host_delta_bf16(cur) : nullptr,
                        q_tile[cur].data());
                    /* Previous async_wr writes q_tile[cur^1]; drain it before launching q_tile[cur]
                     * so file writes stay strictly sequential while quantizing overlaps disk I/O! */
                    if (!join_wr()) return FDIT_LORA_ERR_IO;
                    const size_t nb = static_cast<size_t>((tiles[k].r1 - tiles[k].r0) * K);
                    const int8_t* wr_ptr = q_tile[cur].data();
                    if (k + 1 < run_end) {
                        async_wr = std::thread([&writer, wr_ptr, nb, &wr_ok, &wr_err]() {
                            try {
                                wr_ok = writer.write(wr_ptr, nb, wr_err, sizeof(wr_err));
                            } catch (const std::bad_alloc&) {
                                wr_ok = false;
                                set_err(wr_err, sizeof(wr_err), "out of memory during async write");
                            } catch (const std::exception& e) {
                                wr_ok = false;
                                set_err(wr_err, sizeof(wr_err), "async write error: %s", e.what());
                            } catch (...) {
                                wr_ok = false;
                                set_err(wr_err, sizeof(wr_err), "unknown async write error");
                            }
                        });
                    } else {
                        if (!writer.write(wr_ptr, nb, err, err_cap)) return FDIT_LORA_ERR_IO;
                    }
                }
                if (!join_wr()) return FDIT_LORA_ERR_IO;
            } else {
                for (size_t k = run_start; k < run_end; ++k) {
                    compute_delta_tile_cpu(pool, lora_files, entries, h_a_bufs, tiles[k], K, cpu_delta.data());
                    quantize_row_tile(tiles[k], cpu_delta.data(), nullptr, q_tile[0].data());
                    const size_t nb = static_cast<size_t>((tiles[k].r1 - tiles[k].r0) * K);
                    if (!writer.write(q_tile[0].data(), nb, err, err_cap)) {
                        return FDIT_LORA_ERR_IO;
                    }
                }
            }
        }
    } else {
        /* Tensorwise INT8 scale: 2-pass streaming (Pass 1: global abs_max, Pass 2: quantize & write). */
        const float sc_o = scale_old[0];
        float global_amax = 0.0f;

        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const RowTile& t = tiles[ti];
            const int64_t tm = t.r1 - t.r0;
            if (t.active_entries.empty()) {
                std::vector<float> tmax(static_cast<size_t>(n_thr), 0.0f);
                pool.parallel_rows(tm, [&](int tid, int64_t lo, int64_t hi) {
                    float m = 0.0f;
                    for (int64_t lr = lo; lr < hi; ++lr) {
                        const int8_t* src_row = w_raw + (t.r0 + lr) * K;
                        for (int64_t c = 0; c < K; ++c) {
                            float aw = std::fabs(static_cast<float>(src_row[c]) * sc_o);
                            if (aw > m) m = aw;
                        }
                    }
                    if (m > tmax[static_cast<size_t>(tid)]) tmax[static_cast<size_t>(tid)] = m;
                });
                for (float v : tmax) if (v > global_amax) global_amax = v;
            } else {
                const float* dptr = nullptr;
                if (gpu) {
                    if (!launch_gpu_tile(*gpu, 0, lora_files, entries, d_a_ptrs, h_a_bufs,
                                         t, K, convrot, gsize, err, err_cap) ||
                        !gpu->wait_d2h(0, err, err_cap)) {
                        return FDIT_LORA_ERR_CUDA;
                    }
                    dptr = gpu->host_delta_f32(0);
                } else {
                    compute_delta_tile_cpu(pool, lora_files, entries, h_a_bufs, t, K, cpu_delta.data());
                    dptr = cpu_delta.data();
                }
                std::vector<float> tmax(static_cast<size_t>(n_thr), 0.0f);
                pool.parallel_rows(tm, [&](int tid, int64_t lo, int64_t hi) {
                    float m = 0.0f;
                    for (int64_t lr = lo; lr < hi; ++lr) {
                        const int8_t* src_row = w_raw + (t.r0 + lr) * K;
                        const float* d_row = dptr + lr * K;
                        for (int64_t c = 0; c < K; ++c) {
                            float aw = std::fabs(static_cast<float>(src_row[c]) * sc_o + d_row[c]);
                            if (aw > m) m = aw;
                        }
                    }
                    if (m > tmax[static_cast<size_t>(tid)]) tmax[static_cast<size_t>(tid)] = m;
                });
                for (float v : tmax) if (v > global_amax) global_amax = v;
            }
        }

        float sc_n = global_amax * (1.0f / 127.0f);
        if (!(sc_n > 1e-30f)) sc_n = 1e-30f;
        const float inv_sc = 1.0f / sc_n;
        scale_new_out.assign(1u, sc_n);

        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const RowTile& t = tiles[ti];
            for (int64_t r = t.r0; r < t.r1; r += max_tile_rows) {
                RowTile sub{r, (std::min)(r + max_tile_rows, t.r1), t.active_entries};
                const int64_t tm = sub.r1 - sub.r0;
                const float* dptr = nullptr;
                if (!sub.active_entries.empty()) {
                    if (gpu) {
                        if (!launch_gpu_tile(*gpu, 0, lora_files, entries, d_a_ptrs, h_a_bufs,
                                             sub, K, convrot, gsize, err, err_cap) ||
                            !gpu->wait_d2h(0, err, err_cap)) {
                            return FDIT_LORA_ERR_CUDA;
                        }
                        dptr = gpu->host_delta_f32(0);
                    } else {
                        compute_delta_tile_cpu(pool, lora_files, entries, h_a_bufs, sub, K, cpu_delta.data());
                        dptr = cpu_delta.data();
                    }
                }
                pool.parallel_rows(tm, [&](int tid, int64_t lo, int64_t hi) {
                    LayerMetrics lm{};
                    for (int64_t lr = lo; lr < hi; ++lr) {
                        const int64_t gr = sub.r0 + lr;
                        const int8_t* src_row = w_raw + gr * K;
                        const float* d_row = dptr ? (dptr + lr * K) : nullptr;
                        int8_t* dst_row = q_tile[0].data() + lr * K;
                        RowRng rng(key_seed, static_cast<uint64_t>(gr));
                        for (int64_t c = 0; c < K; ++c) {
                            float wb = static_cast<float>(src_row[c]) * sc_o;
                            float dv = d_row ? d_row[c] : 0.0f;
                            float wr = wb + dv;
                            float s = wr * inv_sc;
                            int8_t q = stochastic ? quant_stochastic_fast(s, rng.next_f32())
                                                  : quant_rtn_fast(s);
                            dst_row[c] = q;
                            if (do_verify) {
                                double wq = static_cast<double>(q) * static_cast<double>(sc_n);
                                double wrd = static_cast<double>(wr);
                                double df = wq - wrd;
                                lm.base2 += static_cast<double>(wb) * static_cast<double>(wb);
                                lm.delta2 += static_cast<double>(dv) * static_cast<double>(dv);
                                lm.dot += wrd * wq;
                                lm.nw2 += wrd * wrd;
                                lm.nr2 += wq * wq;
                                lm.nd2 += df * df;
                            }
                        }
                    }
                    if (do_verify) thr_metrics[static_cast<size_t>(tid)].add(lm);
                });
                const size_t nb = static_cast<size_t>(tm * K);
                if (!writer.write(q_tile[0].data(), nb, err, err_cap)) {
                    return FDIT_LORA_ERR_IO;
                }
            }
        }
    }

    if (gpu) gpu->release_a_cache();
    for (const auto& lm : thr_metrics) metrics_out.add(lm);
    return FDIT_LORA_OK;
}

/* Fold one floating-point (BF16 / F16 / F32) base weight tensor (no Hadamard rotation). */
static int32_t fold_float_tensor(
    const std::string& key,
    const uint8_t* w_raw,
    const std::string& w_dtype,
    int64_t M,
    int64_t K,
    const std::vector<std::unique_ptr<OpenStFile>>& lora_files,
    const std::vector<LoraDeltaEntry>& entries,
    GpuFoldCtx* gpu,
    ThreadPool& pool,
    AtomicFileWriter& writer,
    char* err,
    size_t err_cap)
{
    const size_t eb = static_cast<size_t>(dtype_elem_bytes(w_dtype));
    const size_t tile_floats = gpu ? gpu->tile_floats() : (kDefaultTileBytes / sizeof(float));
    int64_t max_tile_rows = static_cast<int64_t>(tile_floats / static_cast<size_t>(K));
    if (max_tile_rows < 1) {
        set_err(err, err_cap, "float tensor %s width K=%lld exceeds max_tile_bytes",
                key.c_str(), static_cast<long long>(K));
        return FDIT_LORA_ERR_OOM;
    }
    if (max_tile_rows > M) max_tile_rows = M;

    std::vector<float*> d_a_ptrs;
    std::vector<std::vector<float>> h_a_bufs;
    if (!prepare_layer_a(gpu, lora_files, entries, K, false, 256,
                         d_a_ptrs, h_a_bufs, err, err_cap)) {
        return FDIT_LORA_ERR_CUDA;
    }

    std::vector<RowTile> tiles = build_row_tiles(M, max_tile_rows, entries);
    std::vector<float> cpu_delta;
    if (!gpu) cpu_delta.resize(static_cast<size_t>(max_tile_rows * K));
    std::vector<uint8_t> out_tile(static_cast<size_t>(max_tile_rows * K) * eb);

    for (const RowTile& t : tiles) {
        const int64_t tm = t.r1 - t.r0;
        const size_t row_bytes = static_cast<size_t>(K) * eb;
        if (t.active_entries.empty()) {
            if (!writer.write(w_raw + static_cast<size_t>(t.r0) * row_bytes,
                              static_cast<size_t>(tm) * row_bytes, err, err_cap)) {
                return FDIT_LORA_ERR_IO;
            }
            continue;
        }
        const float* dptr = nullptr;
        if (gpu) {
            if (!launch_gpu_tile(*gpu, 0, lora_files, entries, d_a_ptrs, h_a_bufs,
                                 t, K, false, 256, err, err_cap) ||
                !gpu->wait_d2h(0, err, err_cap)) {
                return FDIT_LORA_ERR_CUDA;
            }
            dptr = gpu->host_delta_f32(0);
        } else {
            compute_delta_tile_cpu(pool, lora_files, entries, h_a_bufs, t, K, cpu_delta.data());
            dptr = cpu_delta.data();
        }
        pool.parallel_rows(tm, [&](int /*tid*/, int64_t lo, int64_t hi) {
            std::vector<float> row_f(static_cast<size_t>(K));
            for (int64_t lr = lo; lr < hi; ++lr) {
                const uint8_t* src_r = w_raw + static_cast<size_t>(t.r0 + lr) * row_bytes;
                convert_to_f32(src_r, w_dtype, static_cast<size_t>(K), row_f.data());
                const float* d_r = dptr + lr * K;
                for (int64_t c = 0; c < K; ++c) row_f[static_cast<size_t>(c)] += d_r[c];
                convert_from_f32(row_f.data(), w_dtype, static_cast<size_t>(K),
                                 out_tile.data() + static_cast<size_t>(lr) * row_bytes);
            }
        });
        if (!writer.write(out_tile.data(), static_cast<size_t>(tm) * row_bytes, err, err_cap)) {
            return FDIT_LORA_ERR_IO;
        }
    }
    if (gpu) gpu->release_a_cache();
    return FDIT_LORA_OK;
}

} /* anonymous namespace */

/* ---- Public C ABI ---- */

extern "C" {

FDIT_API void fdit_lora_fold_options_default(FditLoraFoldOptions* opts) {
    if (!opts) return;
    std::memset(opts, 0, sizeof(*opts));
    opts->rounding_mode  = FDIT_LORA_ROUND_STOCHASTIC;
    opts->seed           = 0u;
    opts->allow_unmapped = 0;
    opts->verify_all_i8  = 0;
    opts->force_cpu      = 0;
    opts->num_threads    = 0;
    opts->max_tile_bytes = kDefaultTileBytes;
}

FDIT_API int32_t fdit_lora_parse_spec(
    const char* spec,
    char* out_path,
    size_t out_path_cap,
    float* out_strength)
{
    if (!spec || !spec[0] || !out_path || out_path_cap == 0 || !out_strength) {
        return FDIT_LORA_ERR_INVALID_ARG;
    }
    try {
        std::string s(spec);
        float strength = 1.0f;
        size_t colon = s.rfind(':');
        /* Guard Windows drive letter prefix like "C:\..." (colon at index 1). */
        if (colon != std::string::npos && colon > 1u && colon + 1u < s.size()) {
            std::string tail = s.substr(colon + 1u);
            char* endp = nullptr;
            double v = std::strtod(tail.c_str(), &endp);
            if (endp != tail.c_str() && *endp == '\0') {
                float vf = static_cast<float>(v);
                if (!std::isfinite(v) || !std::isfinite(vf)) {
                    return FDIT_LORA_ERR_INVALID_ARG;
                }
                strength = vf;
                s.resize(colon);
            }
        }
        if (s.empty() || s.size() + 1u > out_path_cap) {
            return FDIT_LORA_ERR_INVALID_ARG;
        }
        std::memcpy(out_path, s.data(), s.size() + 1u);
        *out_strength = strength;
        return FDIT_LORA_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_LORA_ERR_OOM;
    } catch (const std::exception&) {
        return FDIT_LORA_ERR_INVALID_ARG;
    } catch (...) {
        return FDIT_LORA_ERR_INVALID_ARG;
    }
}

FDIT_API int32_t fdit_lora_fold_dry_run(
    const char* base_path,
    const char* const* lora_paths,
    const float* lora_strengths,
    int32_t lora_count,
    int32_t* out_mapped,
    int32_t* out_unmapped,
    char* err_buf,
    size_t err_cap)
{
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (out_mapped) *out_mapped = 0;
    if (out_unmapped) *out_unmapped = 0;
    if (!base_path || !base_path[0] || !lora_paths || lora_count <= 0) {
        set_err(err_buf, err_cap, "invalid arguments to fdit_lora_fold_dry_run");
        return FDIT_LORA_ERR_INVALID_ARG;
    }
    try {
        char local_err[256] = {};
        OpenStFile base;
        int32_t orc = base.open(base_path, local_err, sizeof(local_err));
        if (orc != FDIT_LORA_OK) {
            set_err(err_buf, err_cap, "%s", local_err);
            return orc;
        }
        std::vector<std::unique_ptr<OpenStFile>> lora_files;
        std::unordered_map<std::string, std::vector<LoraDeltaEntry>> mapped;
        std::vector<std::string> unmapped;
        int32_t mapped_total = 0;
        int32_t rc = open_and_map_loras(base, lora_paths, lora_strengths, lora_count,
                                        lora_files, mapped, unmapped, mapped_total,
                                        local_err, sizeof(local_err));
        if (rc != FDIT_LORA_OK) {
            set_err(err_buf, err_cap, "%s", local_err);
            return rc;
        }
        if (out_mapped) *out_mapped = mapped_total;
        if (out_unmapped) *out_unmapped = static_cast<int32_t>(unmapped.size());
        return FDIT_LORA_OK;
    } catch (const std::bad_alloc&) {
        set_err(err_buf, err_cap, "out of memory");
        return FDIT_LORA_ERR_OOM;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, "internal error: %s", e.what());
        return FDIT_LORA_ERR_IO;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown internal error");
        return FDIT_LORA_ERR_IO;
    }
}

FDIT_API int32_t fdit_lora_fold_convrot(
    const char* base_path,
    const char* const* lora_paths,
    const float* lora_strengths,
    int32_t lora_count,
    const char* out_path,
    const FditLoraFoldOptions* opts_in,
    FditLoraProgressCb cb,
    void* user,
    FditLoraFoldStats* out_stats)
{
    const auto t_start = std::chrono::steady_clock::now();

    FditLoraFoldStats stats{};
    stats.min_cos = 1.0;

    auto finish = [&](int32_t code) noexcept -> int32_t {
        const auto t_end = std::chrono::steady_clock::now();
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        if (out_stats) *out_stats = stats;
        return code;
    };

    try {
    if (!base_path || !base_path[0] || !out_path || !out_path[0] || !lora_paths || lora_count <= 0) {
        set_err(stats.error_msg, sizeof(stats.error_msg),
                "invalid arguments (base_path, out_path, lora_paths, lora_count > 0 required)");
        return finish(FDIT_LORA_ERR_INVALID_ARG);
    }

    FditLoraFoldOptions opts{};
    fdit_lora_fold_options_default(&opts);
    if (opts_in) opts = *opts_in;
    if (opts.rounding_mode != FDIT_LORA_ROUND_RTN &&
        opts.rounding_mode != FDIT_LORA_ROUND_STOCHASTIC) {
        set_err(stats.error_msg, sizeof(stats.error_msg),
                "invalid rounding_mode=%d (expected 0=RTN or 1=STOCHASTIC)", opts.rounding_mode);
        return finish(FDIT_LORA_ERR_INVALID_ARG);
    }
    size_t tile_bytes = opts.max_tile_bytes == 0 ? kDefaultTileBytes : opts.max_tile_bytes;
    tile_bytes = (std::max)(kMinTileBytes, (std::min)(kMaxTileBytes, tile_bytes));

    if (files_refer_to_same_path(base_path, out_path)) {
        set_err(stats.error_msg, sizeof(stats.error_msg),
                "out_path must not overwrite base_path in place");
        return finish(FDIT_LORA_ERR_INVALID_ARG);
    }
    for (int32_t i = 0; i < lora_count; ++i) {
        if (lora_paths[i] && files_refer_to_same_path(lora_paths[i], out_path)) {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "out_path must not overwrite lora_paths[%d]", i);
            return finish(FDIT_LORA_ERR_INVALID_ARG);
        }
    }

    /* 1. Open and validate base checkpoint + raw __metadata__. */
    OpenStFile base;
    int32_t base_rc = base.open(base_path, stats.error_msg, sizeof(stats.error_msg));
    if (base_rc != FDIT_LORA_OK) {
        return finish(base_rc);
    }
    std::string raw_meta;
    if (!extract_raw_metadata_json(base.map.data, base.map.size, raw_meta)) {
        set_err(stats.error_msg, sizeof(stats.error_msg),
                "failed to extract __metadata__ from base header");
        return finish(FDIT_LORA_ERR_PARSE);
    }

    std::vector<std::string> ordered_keys;
    ordered_keys.reserve(base.tensors.size());
    for (const auto& kv : base.tensors) {
        if (!validate_tensor_bytes(kv.second)) {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "corrupt base tensor byte size: %s", kv.first.c_str());
            return finish(FDIT_LORA_ERR_PARSE);
        }
        ordered_keys.push_back(kv.first);
    }
    /* Sort by source file offset (zero-byte [x, x] before [x, y]) for strictly sequential mmap reads. */
    std::sort(ordered_keys.begin(), ordered_keys.end(), [&](const std::string& a, const std::string& b) {
        const auto& ia = base.tensors.at(a);
        const auto& ib = base.tensors.at(b);
        if (ia.begin != ib.begin) return ia.begin < ib.begin;
        if (ia.end != ib.end) return ia.end < ib.end;
        return a < b;
    });
    uint64_t prev_end = 0;
    for (const std::string& k : ordered_keys) {
        const auto& info = base.tensors.at(k);
        if (info.begin < prev_end) {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "overlapping base data_offsets at tensor: %s", k.c_str());
            return finish(FDIT_LORA_ERR_PARSE);
        }
        prev_end = info.end;
    }
    stats.total_base_tensors = static_cast<int32_t>(ordered_keys.size());

    /* 2. Open and map all LoRA adapters (fail-closed BEFORE any GPU alloc or disk write!). */
    std::vector<std::unique_ptr<OpenStFile>> lora_files;
    std::unordered_map<std::string, std::vector<LoraDeltaEntry>> mapped;
    std::vector<std::string> unmapped;
    int32_t mapped_total = 0;
    int32_t map_rc = open_and_map_loras(base, lora_paths, lora_strengths, lora_count,
                                        lora_files, mapped, unmapped, mapped_total,
                                        stats.error_msg, sizeof(stats.error_msg));
    if (map_rc != FDIT_LORA_OK) return finish(map_rc);

    stats.mapped_count = mapped_total;
    stats.unmapped_count = static_cast<int32_t>(unmapped.size());
    if (!unmapped.empty() && opts.allow_unmapped == 0) {
        std::string preview;
        size_t show = (std::min<size_t>)(unmapped.size(), 4u);
        for (size_t i = 0; i < show; ++i) {
            if (i > 0) preview += ", ";
            preview += unmapped[i];
        }
        set_err(stats.error_msg, sizeof(stats.error_msg),
                "unmapped LoRA keys (%zu): %s", unmapped.size(), preview.c_str());
        return finish(FDIT_LORA_ERR_UNMAPPED);
    }

    /* 3. Pre-validate every mapped INT8 layer's weight_scale and comfy_quant metadata. */
    struct I8Meta {
        std::string scale_key;
        bool per_row = true;
        bool convrot = false;
        int32_t gsize = 256;
    };
    std::unordered_map<std::string, I8Meta> i8_meta;
    std::unordered_set<std::string> modified_scale_keys;
    for (const auto& kv : mapped) {
        const std::string& wkey = kv.first;
        const fdit::StTensorInfo& wi = base.tensors.at(wkey);
        if (wi.dtype != "I8") continue;
        std::string stem = wkey.substr(0, wkey.size() - 7u);
        I8Meta m;
        m.scale_key = stem + ".weight_scale";
        auto sit = base.tensors.find(m.scale_key);
        if (sit == base.tensors.end()) {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "missing weight_scale for INT8 tensor %s", wkey.c_str());
            return finish(FDIT_LORA_ERR_PARSE);
        }
        const fdit::StTensorInfo& si = sit->second;
        if (!is_supported_float_dtype(si.dtype)) {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "unsupported weight_scale dtype %s for %s", si.dtype.c_str(), wkey.c_str());
            return finish(FDIT_LORA_ERR_PARSE);
        }
        uint64_t sn = 0;
        if (!tensor_numel(si, sn)) {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "invalid weight_scale shape for %s", wkey.c_str());
            return finish(FDIT_LORA_ERR_SHAPE);
        }
        if (si.shape.size() >= 1 && sn == static_cast<uint64_t>(wi.shape[0])) {
            m.per_row = true;
        } else if (sn == 1) {
            m.per_row = false;
        } else {
            set_err(stats.error_msg, sizeof(stats.error_msg),
                    "weight_scale numel %llu incompatible with %s rows=%lld",
                    static_cast<unsigned long long>(sn), wkey.c_str(),
                    static_cast<long long>(wi.shape[0]));
            return finish(FDIT_LORA_ERR_SHAPE);
        }

        std::string cq_key = stem + ".comfy_quant";
        auto cqit = base.tensors.find(cq_key);
        if (cqit != base.tensors.end()) {
            const fdit::StTensorInfo& cqi = cqit->second;
            if (cqi.dtype != "U8" ||
                !parse_comfy_quant_json(base.ptr_of(cqi), static_cast<size_t>(cqi.end - cqi.begin),
                                        m.convrot, m.gsize)) {
                set_err(stats.error_msg, sizeof(stats.error_msg),
                        "invalid comfy_quant JSON for %s", wkey.c_str());
                return finish(FDIT_LORA_ERR_PARSE);
            }
        }
        if (m.convrot) {
            if (!is_power_of_4(m.gsize) || (wi.shape[1] % m.gsize) != 0) {
                set_err(stats.error_msg, sizeof(stats.error_msg),
                        "ConvRot group_size=%d invalid for %s K=%lld",
                        m.gsize, wkey.c_str(), static_cast<long long>(wi.shape[1]));
                return finish(FDIT_LORA_ERR_SHAPE);
            }
        }
        modified_scale_keys.insert(m.scale_key);
        i8_meta.emplace(wkey, std::move(m));
    }

    /* 4. Construct output safetensors header (contiguous 8-byte aligned payload, exact __metadata__). */
    std::string out_hdr;
    out_hdr.reserve(static_cast<size_t>(base.data_base_off) + 128u);
    out_hdr.push_back('{');
    bool need_comma = false;
    if (!raw_meta.empty()) {
        out_hdr.append("\"__metadata__\":");
        out_hdr.append(raw_meta);
        need_comma = true;
    }
    uint64_t cur_off = 0;
    for (const std::string& k : ordered_keys) {
        const fdit::StTensorInfo& info = base.tensors.at(k);
        const uint64_t nbytes = info.end - info.begin;
        uint64_t next_off = 0;
        if (!add_u64_checked(cur_off, nbytes, next_off)) {
            set_err(stats.error_msg, sizeof(stats.error_msg), "output size overflow");
            return finish(FDIT_LORA_ERR_PARSE);
        }
        if (need_comma) out_hdr.push_back(',');
        need_comma = true;
        append_json_escaped(out_hdr, k);
        out_hdr.append(":{\"dtype\":");
        append_json_escaped(out_hdr, info.dtype);
        out_hdr.append(",\"shape\":[");
        for (size_t di = 0; di < info.shape.size(); ++di) {
            if (di > 0) out_hdr.push_back(',');
            out_hdr.append(std::to_string(info.shape[di]));
        }
        out_hdr.append("],\"data_offsets\":[");
        out_hdr.append(std::to_string(cur_off));
        out_hdr.push_back(',');
        out_hdr.append(std::to_string(next_off));
        out_hdr.append("]}");
        cur_off = next_off;
    }
    out_hdr.push_back('}');
    /* Pad JSON header with trailing spaces to 8-byte boundary (safetensors spec convention). */
    while ((out_hdr.size() & 7u) != 0u) out_hdr.push_back(' ');
    if (out_hdr.size() > (128u << 20)) {
        set_err(stats.error_msg, sizeof(stats.error_msg), "output header exceeds 128 MiB");
        return finish(FDIT_LORA_ERR_PARSE);
    }

    /* 5. Open atomic output file BEFORE initializing CUDA (fast-fail on read-only target, 0 VRAM!). */
    AtomicFileWriter writer;
    if (!writer.open(out_path, stats.error_msg, sizeof(stats.error_msg))) {
        return finish(FDIT_LORA_ERR_IO);
    }
    const uint64_t hdr_len_le = static_cast<uint64_t>(out_hdr.size());
    if (!writer.write(&hdr_len_le, 8u, stats.error_msg, sizeof(stats.error_msg)) ||
        !writer.write(out_hdr.data(), out_hdr.size(), stats.error_msg, sizeof(stats.error_msg))) {
        return finish(FDIT_LORA_ERR_IO);
    }

    /* 6. Initialize optional CUDA context + persistent CPU thread pool. */
    GpuFoldCtx gpu_ctx;
    GpuFoldCtx* gpu = nullptr;
    if (!mapped.empty() && opts.force_cpu == 0) {
        if (!gpu_ctx.init(tile_bytes, stats.error_msg, sizeof(stats.error_msg))) {
            return finish(FDIT_LORA_ERR_CUDA);
        }
        gpu = &gpu_ctx;
    }

    int n_threads = opts.num_threads;
    if (n_threads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc == 0u) hc = 4u;
        n_threads = static_cast<int>((std::min<unsigned>)(hc, 16u));
    } else if (n_threads > 32) {
        n_threads = 32;
    }
    ThreadPool pool(mapped.empty() ? 1 : n_threads);

    /* 7. Stream every base tensor in file order (1 tensor / row-tile at a time). */
    std::unordered_map<std::string, uint64_t> pending_scale_patch;
    std::unordered_map<std::string, std::vector<uint8_t>> ready_scales;
    double sum_delta_rel = 0.0;
    double min_cos = 1.0;
    double max_rel_frob = 0.0;
    int32_t verified_cnt = 0;

    const bool stochastic = (opts.rounding_mode == FDIT_LORA_ROUND_STOCHASTIC);
    const int total_cb = static_cast<int>(ordered_keys.size());

    for (size_t idx = 0; idx < ordered_keys.size(); ++idx) {
        const std::string& k = ordered_keys[idx];
        const fdit::StTensorInfo& info = base.tensors.at(k);
        const uint64_t nbytes = info.end - info.begin;

        /* Case A: weight_scale belonging to a folded INT8 tensor. */
        if (modified_scale_keys.count(k) != 0u) {
            auto rit = ready_scales.find(k);
            if (rit != ready_scales.end()) {
                if (!writer.write(rit->second.data(), rit->second.size(),
                                  stats.error_msg, sizeof(stats.error_msg))) {
                    return finish(FDIT_LORA_ERR_IO);
                }
                ready_scales.erase(rit);
            } else {
                pending_scale_patch.emplace(k, writer.position());
                if (!writer.write_zeros(static_cast<size_t>(nbytes),
                                        stats.error_msg, sizeof(stats.error_msg))) {
                    return finish(FDIT_LORA_ERR_IO);
                }
            }
            if (cb) cb(static_cast<int>(idx + 1u), total_cb, k.c_str(), user);
            continue;
        }

        /* Case B: unmodified tensor -- stream bit-identically from mmap. */
        auto mit = mapped.find(k);
        if (mit == mapped.end()) {
            if (!writer.write(base.ptr_of(info), static_cast<size_t>(nbytes),
                              stats.error_msg, sizeof(stats.error_msg))) {
                return finish(FDIT_LORA_ERR_IO);
            }
            if (cb) cb(static_cast<int>(idx + 1u), total_cb, k.c_str(), user);
            continue;
        }

        /* Case C: folded INT8 tensor (with optional ConvRot regular Hadamard rotation). */
        const std::vector<LoraDeltaEntry>& entries = mit->second;
        if (info.dtype == "I8") {
            const I8Meta& im = i8_meta.at(k);
            const fdit::StTensorInfo& si = base.tensors.at(im.scale_key);
            uint64_t sn = 0;
            (void)tensor_numel(si, sn);
            std::vector<float> scale_old(static_cast<size_t>(sn));
            convert_to_f32(base.ptr_of(si), si.dtype, static_cast<size_t>(sn), scale_old.data());

            const bool do_verify = (opts.verify_all_i8 != 0) ||
                                   (stats.i8_layers_folded < 8) ||
                                   ((stats.i8_layers_folded % 24) == 0);
            const uint32_t kseed = stochastic ? stable_key_seed(k, opts.seed) : 0u;

            std::vector<float> scale_new;
            LayerMetrics lm{};
            int32_t frc = fold_i8_tensor(
                k, base.ptr_of(info), info.shape[0], info.shape[1],
                scale_old, im.per_row, im.convrot, im.gsize,
                lora_files, entries, gpu, pool, stochastic, kseed, do_verify,
                writer, scale_new, lm, stats.error_msg, sizeof(stats.error_msg));
            if (frc != FDIT_LORA_OK) return finish(frc);

            std::vector<uint8_t> scale_bytes(static_cast<size_t>(si.end - si.begin));
            convert_from_f32(scale_new.data(), si.dtype, scale_new.size(), scale_bytes.data());

            auto pit = pending_scale_patch.find(im.scale_key);
            if (pit != pending_scale_patch.end()) {
                if (!writer.write_at(pit->second, scale_bytes.data(), scale_bytes.size(),
                                     stats.error_msg, sizeof(stats.error_msg))) {
                    return finish(FDIT_LORA_ERR_IO);
                }
                pending_scale_patch.erase(pit);
            } else {
                ready_scales.emplace(im.scale_key, std::move(scale_bytes));
            }

            if (do_verify) {
                double nw = std::sqrt(lm.nw2);
                double nr = std::sqrt(lm.nr2);
                double nd = std::sqrt(lm.nd2);
                double cos_v = (nw > 1e-12 && nr > 1e-12) ? (lm.dot / (nw * nr)) : 1.0;
                double rel_err = nd / (std::max)(nw, 1e-12);
                double d_rel = std::sqrt(lm.delta2) / (std::max)(std::sqrt(lm.base2), 1e-12);
                if (cos_v < min_cos) min_cos = cos_v;
                if (rel_err > max_rel_frob) max_rel_frob = rel_err;
                sum_delta_rel += d_rel;
                ++verified_cnt;
            }
            ++stats.i8_layers_folded;
        } else {
            /* Case D: folded BF16 / F16 / F32 base weight tensor. */
            int32_t frc = fold_float_tensor(
                k, base.ptr_of(info), info.dtype, info.shape[0], info.shape[1],
                lora_files, entries, gpu, pool, writer,
                stats.error_msg, sizeof(stats.error_msg));
            if (frc != FDIT_LORA_OK) return finish(frc);
            ++stats.bf16_layers_folded;
        }

        if (cb) cb(static_cast<int>(idx + 1u), total_cb, k.c_str(), user);
    }

    if (gpu) {
        stats.peak_vram_bytes = gpu->peak_vram_bytes();
        gpu_ctx.destroy();
        gpu = nullptr;
    }

    if (!pending_scale_patch.empty() || !ready_scales.empty()) {
        set_err(stats.error_msg, sizeof(stats.error_msg),
                "internal error: unresolved weight_scale entries");
        return finish(FDIT_LORA_ERR_IO);
    }

    uint64_t final_bytes = 0;
    if (!writer.commit(final_bytes, stats.error_msg, sizeof(stats.error_msg))) {
        return finish(FDIT_LORA_ERR_IO);
    }

    stats.verified_i8_layers = verified_cnt;
    stats.min_cos = (verified_cnt > 0) ? min_cos : 1.0;
    stats.mean_delta_rel_norm = (verified_cnt > 0) ? (sum_delta_rel / static_cast<double>(verified_cnt)) : 0.0;
    stats.max_rel_frob_err = max_rel_frob;
    stats.out_size_bytes = final_bytes;
    return finish(FDIT_LORA_OK);
    } catch (const std::bad_alloc&) {
        set_err(stats.error_msg, sizeof(stats.error_msg), "out of memory");
        return finish(FDIT_LORA_ERR_OOM);
    } catch (const std::exception& e) {
        set_err(stats.error_msg, sizeof(stats.error_msg), "internal error: %s", e.what());
        return finish(FDIT_LORA_ERR_IO);
    } catch (...) {
        set_err(stats.error_msg, sizeof(stats.error_msg), "unknown internal error");
        return finish(FDIT_LORA_ERR_IO);
    }
}

} /* extern "C" */
