#ifndef FERRITE_DIT_SAFETENSORS_HPP
#define FERRITE_DIT_SAFETENSORS_HPP

/*
 * Portable Zero-Dependency Safetensors Read-Only Loader (Win32 CreateFileMappingW + POSIX mmap).
 * Shared between fdit_flux3_engine.cpp and fdit_flux2_vae.cu.
 * Hardened against untrusted headers (#282 P1-2: depth<=64 recursion bound, wrap-free offset checks).
 */
#include <ctype.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace fdit {

struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hfile = INVALID_HANDLE_VALUE;
    HANDLE hmap  = nullptr;
#else
    int fd = -1;
#endif

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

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
        if (GetFileType(hfile) != FILE_TYPE_DISK) { close_file(); return false; }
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
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) { close_file(); return false; }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close_file(); return false; }
#if defined(POSIX_FADV_SEQUENTIAL)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL); // best-effort readahead hint
#endif
#if defined(MADV_SEQUENTIAL)
        (void)::madvise(p, size, MADV_SEQUENTIAL); // best-effort sequential fault hint
#endif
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
        if (depth > 64) return false;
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

inline bool parse_safetensors_header_bounded(
    const uint8_t* data, size_t data_avail, size_t file_size,
    uint64_t& data_base_off,
    std::unordered_map<std::string, StTensorInfo>& out_map)
{
    if (file_size < 8 || data_avail < 8) return false;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, data, 8);
    if (hdr_len == 0 || hdr_len > (128ULL << 20) || hdr_len > file_size - 8 || hdr_len > data_avail - 8) return false;
    data_base_off = 8 + hdr_len;

    // Pre-size the map to avoid incremental rehash churn on untrusted headers.
    size_t est = static_cast<size_t>(hdr_len / 96u);
    if (est < 64u) est = 64u;
    if (est > 16384u) est = 16384u;
    out_map.reserve(est);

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
            if (info.end < info.begin || info.end > file_size - data_base_off) return false;
            /* #460 P2-2: reject duplicate tensor names rather than silently dropping the second entry. */
            if (!out_map.emplace(std::move(name), std::move(info)).second) return false;
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) return false;
    }
    return true;
}

inline bool parse_safetensors_header(
    const uint8_t* data, size_t file_size,
    uint64_t& data_base_off,
    std::unordered_map<std::string, StTensorInfo>& out_map)
{
    return parse_safetensors_header_bounded(data, file_size, file_size, data_base_off, out_map);
}

#ifdef _WIN32
/*
 * Win32 Zero-MMap Positioned File Reader: avoids both 4 KB demand-fault storms on multi-GB
 * MapViewOfFile views and the ~0.7-1.0 s MiUnmapViewOfSection TLB shootdown on UnmapViewOfFile.
 * Per-thread FILE_ATTRIBUTE_NORMAL handles let multi-threaded ReadFile saturate cached & NVMe I/O.
 */
struct WinFileReader {
    HANDLE hfile = INVALID_HANDLE_VALUE;
    size_t size = 0;
    std::vector<wchar_t> wpath;

    WinFileReader() = default;
    WinFileReader(const WinFileReader&) = delete;
    WinFileReader& operator=(const WinFileReader&) = delete;

    static bool pread_handle(HANDLE h, uint64_t off, void* dst, size_t len) {
        if (len == 0) return true;
        if (h == INVALID_HANDLE_VALUE || !dst) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = len;
        while (rem > 0) {
            const DWORD chunk = static_cast<DWORD>(rem > (1u << 30) ? (1u << 30) : rem);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off & 0xffffffffULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            if (!ReadFile(h, p, chunk, &got, &ov) || got == 0) return false;
            p += got;
            off += got;
            rem -= got;
        }
        return true;
    }

    bool open_ro(const char* path) {
        close_file();
        if (!path || !path[0]) return false;
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
        if (wlen <= 0) return false;
        wpath.resize(static_cast<size_t>(wlen));
        if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen) <= 0) {
            wpath.clear();
            return false;
        }
        hfile = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hfile == INVALID_HANDLE_VALUE) { wpath.clear(); return false; }
        if (GetFileType(hfile) != FILE_TYPE_DISK) { close_file(); return false; }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hfile, &li) || li.QuadPart <= 0) { close_file(); return false; }
        size = static_cast<size_t>(li.QuadPart);
        return true;
    }

    HANDLE open_worker_handle() const {
        if (wpath.empty()) return INVALID_HANDLE_VALUE;
        return CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    bool pread_exact(uint64_t off, void* dst, size_t len) const {
        if (off > size || len > size - off) return false;
        return pread_handle(hfile, off, dst, len);
    }

    bool parse_header(uint64_t& data_base_off, std::unordered_map<std::string, StTensorInfo>& out_map) const {
        if (hfile == INVALID_HANDLE_VALUE || size < 8) return false;
        uint64_t hdr_len = 0;
        if (!pread_exact(0, &hdr_len, 8)) return false;
        if (hdr_len == 0 || hdr_len > (128ULL << 20) || hdr_len > size - 8) return false;
        std::vector<uint8_t> hdr_buf(static_cast<size_t>(8ULL + hdr_len));
        memcpy(hdr_buf.data(), &hdr_len, 8);
        if (!pread_exact(8, hdr_buf.data() + 8, static_cast<size_t>(hdr_len))) return false;
        return parse_safetensors_header_bounded(hdr_buf.data(), hdr_buf.size(), size, data_base_off, out_map);
    }

    void close_file() {
        if (hfile != INVALID_HANDLE_VALUE) { CloseHandle(hfile); hfile = INVALID_HANDLE_VALUE; }
        size = 0;
        wpath.clear();
    }

    ~WinFileReader() { close_file(); }
};
#endif

} /* namespace fdit */

#endif /* FERRITE_DIT_SAFETENSORS_HPP */
