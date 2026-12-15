/*
 * Standalone ZERO-Python / ZERO-PyTorch / ZERO-cuDNN FLUX.2 & FLUX.3 E2E CLI (Windows + Linux).
 *
 * Supports:
 *   1. Fixed-step microbenchmark & PyTorch step-oracle verifier (--verify-dump <dir>)
 *   2. Full Euler denoising loop (--euler, --noise-bin / --seed, --txt-bin, --prog-ramp / --prog-sparge,
 *      --fbc-thr <f> --fbc-max <n>, --save-latent <out.bin>)
 *   3. Strict 2-stage ZERO-SWAP C++ Hann Tiled BF16 VAE decode -> zero-dep PNG & P6 PPM
 *      (--vae flux2-vae.safetensors --out-png out.png --out-ppm out.ppm --vae-tile 64 --vae-overlap 12)
 *   4. Standalone VAE-only decode (--vae-only --latent-bin lat.bin --lat-h 64 --lat-w 64 --vae ... --out-png ...)
 */
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

static FILE* cli_fopen(const std::string& path, const char* mode) {
#ifdef _WIN32
    int wp_len = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    int wm_len = MultiByteToWideChar(CP_UTF8, 0, mode, -1, nullptr, 0);
    if (wp_len <= 0 || wm_len <= 0) return nullptr;
    std::vector<wchar_t> wp(static_cast<size_t>(wp_len));
    std::vector<wchar_t> wm(static_cast<size_t>(wm_len));
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wp_len);
    MultiByteToWideChar(CP_UTF8, 0, mode, -1, wm.data(), wm_len);
    return _wfopen(wp.data(), wm.data());
#else
    return fopen(path.c_str(), mode);
#endif
}

static bool cli_fseek64(FILE* f, int64_t off, int origin) {
#ifdef _WIN32
    return _fseeki64(f, off, origin) == 0;
#else
    return fseeko(f, static_cast<off_t>(off), origin) == 0;
#endif
}

static int64_t cli_ftell64(FILE* f) {
#ifdef _WIN32
    return static_cast<int64_t>(_ftelli64(f));
#else
    return static_cast<int64_t>(ftello(f));
#endif
}

static bool read_bin(const std::string& path, std::vector<uint8_t>& buf) {
    FILE* f = cli_fopen(path, "rb");
    if (!f) return false;
    if (!cli_fseek64(f, 0, SEEK_END)) { fclose(f); return false; }
    int64_t sz = cli_ftell64(f);
    if (sz <= 0 || static_cast<uint64_t>(sz) > static_cast<uint64_t>(SIZE_MAX)) { fclose(f); return false; }
    if (!cli_fseek64(f, 0, SEEK_SET)) { fclose(f); return false; }
    buf.resize(static_cast<size_t>(sz));
    size_t got = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    return got == buf.size();
}

static bool write_bin(const std::string& path, const void* data, size_t nbytes) {
    FILE* f = cli_fopen(path, "wb");
    if (!f) return false;
    size_t put = fwrite(data, 1, nbytes, f);
    int rc = fclose(f);
    return (put == nbytes) && (rc == 0);
}

static bool write_ppm_rgb8(const std::string& path, const uint8_t* rgb, int32_t w, int32_t h) {
    FILE* f = cli_fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    size_t nb = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    size_t put = fwrite(rgb, 1, nb, f);
    int rc = fclose(f);
    return (put == nb) && (rc == 0);
}

/* Minimal zero-dependency valid PNG writer (RFC-2083 + RFC-1950/1951 stored DEFLATE blocks). */
/* Stack-target BE32 writer: avoids a heap allocation for the 13-byte IHDR payload. */
static void put_be32_u8(uint8_t* out, uint32_t v) {
    out[0] = static_cast<uint8_t>((v >> 24) & 0xffu);
    out[1] = static_cast<uint8_t>((v >> 16) & 0xffu);
    out[2] = static_cast<uint8_t>((v >> 8) & 0xffu);
    out[3] = static_cast<uint8_t>(v & 0xffu);
}

/* RFC-1950/2083 adler32_combine: merge two adler32 checksums separated by len2 bytes. */
static uint32_t adler32_combine_u32(uint32_t adler1, uint32_t adler2, size_t len2) {
    if (len2 == 0u) return adler1;
    constexpr uint64_t BASE = 65521u;
    uint64_t rem = len2 % BASE;
    uint64_t sum1 = adler1 & 0xffffu;
    uint64_t sum2 = (rem * sum1) % BASE;
    sum1 += (adler2 & 0xffffu) + BASE - 1u;
    sum2 += ((adler1 >> 16) & 0xffffu) + ((adler2 >> 16) & 0xffffu) + BASE - rem;
    return static_cast<uint32_t>(((sum2 % BASE) << 16) | (sum1 % BASE));
}
/* zlib crc32_combine (GF(2) matrix square-and-multiply), poly 0xEDB88320. */
static uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0u;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}
static void gf2_matrix_square(uint32_t* sq, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) sq[n] = gf2_matrix_times(mat, mat[n]);
}
static uint32_t crc32_combine_u32(uint32_t crc1, uint32_t crc2, size_t len2) {
    if (len2 == 0u) return crc1;
    uint32_t even[32], odd[32];
    odd[0] = 0xedb88320u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    size_t l = len2;
    for (;;) {
        gf2_matrix_square(even, odd);
        if (l & 1u) crc1 = gf2_matrix_times(even, crc1);
        l >>= 1;
        if (l == 0u) break;
        gf2_matrix_square(odd, even);
        if (l & 1u) crc1 = gf2_matrix_times(odd, crc1);
        l >>= 1;
        if (l == 0u) break;
    }
    return crc1 ^ crc2;
}
/* Slice-by-8 IEEE CRC-32 update over n bytes starting from crc (Sarwate, poly 0xEDB88320). */
static uint32_t crc32_slice8_update(const uint32_t (*crc_tab)[256], uint32_t crc, const uint8_t* p, size_t n) {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    size_t i = 0;
    while (i + 8u <= n) {
        uint32_t lo, hi;
        memcpy(&lo, p + i, 4);
        memcpy(&hi, p + i + 4, 4);
        crc ^= lo;
        crc = crc_tab[7][crc & 0xffu] ^ crc_tab[6][(crc >> 8) & 0xffu] ^
              crc_tab[5][(crc >> 16) & 0xffu] ^ crc_tab[4][(crc >> 24) & 0xffu] ^
              crc_tab[3][hi & 0xffu] ^ crc_tab[2][(hi >> 8) & 0xffu] ^
              crc_tab[1][(hi >> 16) & 0xffu] ^ crc_tab[0][(hi >> 24) & 0xffu];
        i += 8u;
    }
    for (; i < n; ++i) crc = (crc >> 8) ^ crc_tab[0][(crc ^ p[i]) & 0xffu];
#else
    for (size_t i = 0; i < n; ++i) crc = (crc >> 8) ^ crc_tab[0][(crc ^ p[i]) & 0xffu];
#endif
    return crc;
}

static void write_png_chunk(FILE* f, const char type[4], const uint8_t* payload, uint32_t len) {
    uint8_t hdr[8];
    hdr[0] = static_cast<uint8_t>((len >> 24) & 0xffu);
    hdr[1] = static_cast<uint8_t>((len >> 16) & 0xffu);
    hdr[2] = static_cast<uint8_t>((len >> 8) & 0xffu);
    hdr[3] = static_cast<uint8_t>(len & 0xffu);
    memcpy(hdr + 4, type, 4);
    fwrite(hdr, 1, 8, f);
    /* Slice-by-8 IEEE CRC-32 (Sarwate, poly 0xEDB88320): breaks the 1-byte loop-carried
     * dependency into 8 independent table lookups per 8 bytes -> ~5x faster, RFC-2083 identical. */
    static const uint32_t (*crc_tab)[256] = [] {
        static uint32_t t[8][256];
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xedb88320u & static_cast<uint32_t>(-static_cast<int32_t>(c & 1u)));
            t[0][n] = c;
        }
        for (int s = 1; s < 8; ++s)
            for (uint32_t n = 0; n < 256; ++n)
                t[s][n] = (t[s - 1][n] >> 8) ^ t[0][t[s - 1][n] & 0xffu];
        return t;
    }();
    uint32_t crc_type = 0xffffffffu;
    for (int i = 0; i < 4; ++i) crc_type = (crc_type >> 8) ^ crc_tab[0][(crc_type ^ static_cast<uint8_t>(type[i])) & 0xffu];
    uint32_t crc;
    const size_t nt = std::min<size_t>(8u, std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency())));
    if (len >= (4u << 20) && nt > 1u) {
        std::vector<uint32_t> slice_crc(nt, 0u);
        std::vector<std::thread> threads;
        struct JoinAllGuard {
            std::vector<std::thread>* ts;
            ~JoinAllGuard() { for (std::thread& t : *ts) if (t.joinable()) t.join(); }
        } join_guard{&threads};
        bool wrote = false;
        try {
            for (size_t t = 0; t < nt; ++t) {
                threads.emplace_back([&, t]() {
                    size_t lo = (static_cast<size_t>(len) * t) / nt;
                    size_t hi = (static_cast<size_t>(len) * (t + 1u)) / nt;
                    slice_crc[t] = ~crc32_slice8_update(crc_tab, 0xffffffffu, payload + lo, hi - lo);
                });
            }
            fwrite(payload, 1, len, f);   /* overlap: main-thread write while CRC threads run */
            wrote = true;
            for (std::thread& t : threads) if (t.joinable()) t.join();
            uint32_t acc = ~crc_type;
            for (size_t t = 0; t < nt; ++t) {
                size_t lo = (static_cast<size_t>(len) * t) / nt;
                size_t hi = (static_cast<size_t>(len) * (t + 1u)) / nt;
                acc = crc32_combine_u32(acc, slice_crc[t], hi - lo);
            }
            crc = acc;
        } catch (...) {
            for (std::thread& t : threads) if (t.joinable()) t.join();
            if (!wrote) fwrite(payload, 1, len, f);
            crc = ~crc32_slice8_update(crc_tab, crc_type, payload, len);
        }
    } else {
        if (len > 0u) fwrite(payload, 1, len, f);
        crc = ~crc32_slice8_update(crc_tab, crc_type, payload, len);
    }
    uint8_t cb[4] = {
        static_cast<uint8_t>((crc >> 24) & 0xffu),
        static_cast<uint8_t>((crc >> 16) & 0xffu),
        static_cast<uint8_t>((crc >> 8) & 0xffu),
        static_cast<uint8_t>(crc & 0xffu),
    };
    fwrite(cb, 1, 4, f);
}

/* Branch-free NMAX-chunked Adler-32 (RFC-1950/2083): accumulate raw sums for up to
 * NMAX=5552 bytes, then reduce mod 65521 once per chunk. Bit-identical to the previous
 * per-byte deferred-modulo loop (mod is associative); the 8-byte unroll keeps the inner
 * loop tight while pending keeps every chunk <= NMAX so s2 never overflows uint32_t. */
struct Adler32Acc {
    uint32_t s1 = 1u, s2 = 0u;   /* reduced state between chunks */
    uint64_t a1 = 0u, a2 = 0u;   /* raw accumulators within a chunk */
    size_t pending = 0u;         /* bytes accumulated since last reduce */
    static constexpr uint32_t BASE = 65521u;
    static constexpr size_t NMAX = 5552u;
    void reduce() {
        if (pending == 0u) return;
        s1 = static_cast<uint32_t>((s1 + a1) % BASE);
        s2 = static_cast<uint32_t>((s2 + a2) % BASE);
        a1 = 0u; a2 = 0u; pending = 0u;
    }
    void update(const uint8_t* p, size_t n) {
        size_t pos = 0;
        while (pos < n) {
            size_t room_adler = NMAX - pending;
            size_t chunk = std::min(n - pos, room_adler);
            size_t i = 0;
            for (; i + 8u <= chunk; i += 8u) {
                const uint8_t* q = p + pos + i;
                uint64_t v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
                uint64_t v4 = q[4], v5 = q[5], v6 = q[6], v7 = q[7];
                uint64_t A = a1;
                uint64_t sum8 = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
                uint64_t wsum = 8u * v0 + 7u * v1 + 6u * v2 + 5u * v3 +
                              4u * v4 + 3u * v5 + 2u * v6 + 1u * v7;
                a1 += sum8;
                a2 += 8u * s1 + 8u * A + wsum;
            }
            for (; i < chunk; ++i) {
                uint64_t v = p[pos + i];
                a1 += v;
                a2 += s1 + a1;   /* running s1 = reduced s1 + raw a1 */
            }
            pending += chunk;
            if (pending == NMAX) reduce();
            pos += chunk;
        }
    }
    uint32_t finish() { reduce(); return (s2 << 16) | s1; }
};

static bool write_png_rgb8(const std::string& path, const uint8_t* rgb, int32_t w, int32_t h) {
    if (w <= 0 || h <= 0) return false;
    FILE* f = cli_fopen(path, "wb");
    if (!f) return false;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);

    /* Stack IHDR payload: no heap allocation for the fixed 13-byte header. */
    uint8_t ihdr[13];
    put_be32_u8(ihdr + 0, static_cast<uint32_t>(w));
    put_be32_u8(ihdr + 4, static_cast<uint32_t>(h));
    ihdr[8] = 8; /* bit depth */
    ihdr[9] = 2; /* color type: truecolor RGB */
    ihdr[10] = 0; /* compression */
    ihdr[11] = 0; /* filter */
    ihdr[12] = 0; /* interlace */
    write_png_chunk(f, "IHDR", ihdr, 13u);

    /* Build raw scanlines: [filter=0, R, G, B, ...] wrapped in stored DEFLATE blocks (<= 65535 B). */
    const size_t row_bytes = static_cast<size_t>(w) * 3u;
    const size_t stride = 1u + row_bytes;
    const size_t raw_total = stride * static_cast<size_t>(h);
    const size_t max_blk = 65535u;
    const size_t n_blks = (raw_total + max_blk - 1u) / max_blk;
    /* Guard against size_t overflow in the DEFLATE envelope. */
    if (raw_total > SIZE_MAX - 6u || (n_blks + 1u) * 5u > SIZE_MAX - raw_total - 6u) {
        fclose(f);
        return false;
    }
    const size_t zcap = 2u + raw_total + (n_blks + 1u) * 5u + 4u;
    std::unique_ptr<uint8_t[]> zbuf(new uint8_t[zcap]);
    size_t zpos = 0;
    zbuf[zpos++] = 0x78u; /* CMF: deflate 32K window */
    zbuf[zpos++] = 0x01u; /* FLG: FCHECK (0x7801 % 31 == 0) */
    /* Stored DEFLATE block layout: n_full full 65535-B blocks (BFINAL=0) + 1 final block
     * (BFINAL=1) covering the tail (even when empty). total_blks = n_full + 1. */
    const size_t n_full = raw_total / max_blk;
    const size_t total_blks = n_full + 1u;

    bool parallel_done = false;
    if (raw_total >= (8ULL << 20)) {
        const size_t nt = std::min<size_t>(8u, std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency())));
        if (nt > 1u) {
            std::vector<uint32_t> slice_adler(nt, 0u);
            std::vector<size_t> slice_len(nt, 0u);
            std::vector<std::thread> threads;
            struct JoinAllGuard {
                std::vector<std::thread>* ts;
                ~JoinAllGuard() { for (std::thread& t : *ts) if (t.joinable()) t.join(); }
            } join_guard{&threads};
            try {
                for (size_t t = 0; t < nt; ++t) {
                    threads.emplace_back([&, t]() {
                        Adler32Acc acc;
                        size_t raw_bytes = 0u;
                        size_t b_lo = (total_blks * t) / nt;
                        size_t b_hi = (total_blks * (t + 1u)) / nt;
                        for (size_t b = b_lo; b < b_hi; ++b) {
                            size_t blk_raw_lo = b * max_blk;
                            size_t blk_raw_hi = std::min(blk_raw_lo + max_blk, raw_total);
                            size_t blk_len = blk_raw_hi - blk_raw_lo;
                            uint8_t* hp = zbuf.get() + 2u + b * (5u + max_blk);
                            hp[0] = (b == n_full) ? 0x01u : 0x00u;
                            uint16_t blen = static_cast<uint16_t>(blk_len);
                            uint16_t nlen = static_cast<uint16_t>(~blen);
                            hp[1] = static_cast<uint8_t>(blen & 0xffu);
                            hp[2] = static_cast<uint8_t>((blen >> 8) & 0xffu);
                            hp[3] = static_cast<uint8_t>(nlen & 0xffu);
                            hp[4] = static_cast<uint8_t>((nlen >> 8) & 0xffu);
                            uint8_t* dst = hp + 5u;
                            size_t off = blk_raw_lo;
                            size_t rem = blk_len;
                            size_t y = off / stride;
                            size_t x = off - y * stride;
                            const uint8_t fz = 0u;
                            while (rem > 0u) {
                                if (x == 0u) {
                                    *dst++ = 0u;
                                    acc.update(&fz, 1u);
                                    x = 1u;
                                    --rem;
                                } else {
                                    size_t take = std::min(rem, stride - x);
                                    const uint8_t* src = rgb + y * row_bytes + (x - 1u);
                                    memcpy(dst, src, take);
                                    acc.update(src, take);
                                    dst += take;
                                    x += take;
                                    rem -= take;
                                    if (x == stride) { x = 0u; ++y; }
                                }
                            }
                            raw_bytes += blk_len;
                        }
                        slice_adler[t] = acc.finish();
                        slice_len[t] = raw_bytes;
                    });
                }
                for (std::thread& t : threads) if (t.joinable()) t.join();
                uint32_t adler = slice_adler[0];
                for (size_t t = 1; t < nt; ++t) adler = adler32_combine_u32(adler, slice_adler[t], slice_len[t]);
                const size_t tail_len = raw_total - n_full * max_blk;
                const size_t adler_off = 2u + n_full * (5u + max_blk) + 5u + tail_len;
                put_be32_u8(zbuf.get() + adler_off, adler);
                zpos = adler_off + 4u;
                parallel_done = true;
            } catch (...) {
                for (std::thread& t : threads) if (t.joinable()) t.join();
                parallel_done = false;
            }
        }
    }

    if (!parallel_done) {
        /* Sequential path: NMAX-chunked Adler-32 + stored DEFLATE blocks via feed_bytes. */
        size_t blk_hdr = 2u;   /* start of current stored-block header slot */
        size_t blk_len = 0u;   /* bytes accumulated in the current stored block */
        zpos = 2u + 5u;        /* reserve the first block's 5-byte header slot */
        Adler32Acc acc;
        auto patch_blk_hdr = [&](bool is_final) {
            uint16_t blen = static_cast<uint16_t>(blk_len);
            uint16_t nlen = static_cast<uint16_t>(~blen);
            uint8_t* hp = zbuf.get() + blk_hdr;
            hp[0] = is_final ? 0x01u : 0x00u;
            hp[1] = static_cast<uint8_t>(blen & 0xffu);
            hp[2] = static_cast<uint8_t>((blen >> 8) & 0xffu);
            hp[3] = static_cast<uint8_t>(nlen & 0xffu);
            hp[4] = static_cast<uint8_t>((nlen >> 8) & 0xffu);
        };
        auto feed_bytes = [&](const uint8_t* p, size_t n) {
            size_t pos = 0;
            while (pos < n) {
                size_t room = max_blk - blk_len;
                size_t take = std::min(n - pos, room);
                acc.update(p + pos, take);
                memcpy(zbuf.get() + zpos, p + pos, take);
                zpos += take;
                blk_len += take;
                pos += take;
                if (blk_len == max_blk) {
                    patch_blk_hdr(false);
                    blk_hdr = zpos;   /* next block's header slot starts here */
                    zpos += 5u;       /* reserve it */
                    blk_len = 0u;
                }
            }
        };
        uint8_t fzero = 0u;
        for (int32_t y = 0; y < h; ++y) {
            feed_bytes(&fzero, 1u);
            feed_bytes(rgb + static_cast<size_t>(y) * row_bytes, row_bytes);
        }
        patch_blk_hdr(true);          /* always emit the final block, even when blk_len == 0 */
        put_be32_u8(zbuf.get() + zpos, acc.finish());
        zpos += 4u;
    }

    /* Emit IDAT in 16 MiB chunks so uint32_t chunk length never overflows even at 4K+! */
    const size_t max_idat = 16ULL << 20;
    for (size_t off = 0; off < zpos; off += max_idat) {
        size_t take = std::min(zpos - off, max_idat);
        write_png_chunk(f, "IDAT", zbuf.get() + off, static_cast<uint32_t>(take));
    }
    write_png_chunk(f, "IEND", nullptr, 0u);
    int ferr = ferror(f);
    int rc = fclose(f);
    return (ferr == 0) && (rc == 0);
}

/* Deterministic SplitMix64 + Box-Muller N(0,1) BF16 noise generator (portable Win/Linux). */
static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_gaussian_bf16(std::vector<uint8_t>& buf, size_t n_elems, uint64_t seed) {
    buf.resize(n_elems * 2u);
    __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(buf.data());
    uint64_t st = seed;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (size_t i = 0; i < n_elems; i += 2) {
        double u1 = (static_cast<double>(splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = (static_cast<double>(splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1));
        p[i] = __float2bfloat16(static_cast<float>(r * cos(kTwoPi * u2)));
        if (i + 1 < n_elems) p[i + 1] = __float2bfloat16(static_cast<float>(r * sin(kTwoPi * u2)));
    }
}

static inline bool cli_no_preload_vae() {
    const char* e = std::getenv("FDIT_NO_PRELOAD_VAE");
    return (e != nullptr && e[0] == '1' && e[1] == '\0');
}

static bool parse_i32_csv_or_bin(const std::string& arg, std::vector<int32_t>& out) {
    out.clear();
    if (arg.empty()) return false;
    /* Try binary int32 file first if arg contains no comma and exists on disk. */
    if (arg.find(',') == std::string::npos) {
        std::vector<uint8_t> raw;
        if (read_bin(arg, raw)) {
            if (raw.empty() || (raw.size() % 4u) != 0u) return false;
            out.resize(raw.size() / 4u);
            memcpy(out.data(), raw.data(), raw.size());
            return true;
        }
    }
    const char* p = arg.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        char* end = nullptr;
        long v = strtol(p, &end, 10);
        if (end == p) return false;
        out.push_back(static_cast<int32_t>(v));
        p = end;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == ',') ++p;
        else if (*p != '\0') return false;
    }
    return !out.empty();
}

static bool parse_u8_csv_or_bin(const std::string& arg, std::vector<uint8_t>& out) {
    out.clear();
    if (arg.empty()) return false;
    if (arg.find(',') == std::string::npos) {
        if (read_bin(arg, out)) return !out.empty();
    }
    const char* p = arg.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        char* end = nullptr;
        long v = strtol(p, &end, 10);
        if (end == p) return false;
        out.push_back(static_cast<uint8_t>(v != 0 ? 1u : 0u));
        p = end;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == ',') ++p;
        else if (*p != '\0') return false;
    }
    return !out.empty();
}

enum ShiftMode {
    kShiftAuto = 0,   /* flow_map=1 -> Flux3 ref shift (1.93586); flow_map=0 -> linear (preserves golden hashes) */
    kShiftFlux2 = 1,  /* Flux2Scheduler empirical mu(seq, steps) */
    kShiftFlux3 = 2,  /* ComfyUI Flux3 ModelSamplingFlux shift (mu = ln(6.93) = 1.93586) */
    kShiftCustom = 3, /* Explicit --shift <mu> (0.0 forces unshifted linear even on flow_map=1) */
};

static double resolve_shift_mu(ShiftMode mode, float custom_mu, int32_t flow_map,
                               int32_t lat_h, int32_t lat_w, int32_t steps) {
    constexpr double kFlux3ShiftMu = 1.93586; /* ComfyUI supported_models.Flux3: mu = ln(6.93) */
    if (mode == kShiftFlux2) {
        const double seq = static_cast<double>(lat_h) * static_cast<double>(lat_w);
        const double m200 = 0.00016927 * seq + 0.45666666;
        const double m10  = 8.73809524e-05 * seq + 1.89833333;
        return (seq > 4300.0) ? m200 : (((m200 - m10) / 190.0) * steps + (m200 - 200.0 * ((m200 - m10) / 190.0)));
    }
    if (mode == kShiftFlux3) return kFlux3ShiftMu;
    if (mode == kShiftCustom) return static_cast<double>(custom_mu);
    return (flow_map != 0) ? kFlux3ShiftMu : 0.0;
}

static inline float apply_flux_shift(float u, double mu) {
    if (mu <= 0.0 || u <= 0.0f || u >= 1.0f) return u;
    const double emu = exp(mu);
    return static_cast<float>(emu / (emu + (1.0 / static_cast<double>(u) - 1.0)));
}

int main(int argc, char** argv) {
    std::string ckpt, dump_dir, vae_path, noise_bin, init_lat_bin, txt_bin, latent_bin, save_lat, out_ppm, out_png;
    std::string te_model, te_mode_str = "auto", prompt_ids_arg, prompt_mask_arg, te_layers_arg, te_out_bin;
    std::string save_ref_kv, load_ref_kv, neg_cond_bin, neg_ids_arg, neg_mask_arg, diff_mask_bin, detail_mask_bin;
    std::string attn_str = "sage";
    float sol_tau = 0.50f;
    float sparge_sim = 0.55f;
    float fbc_thr = 0.0f;
    float denoise = 1.0f;
    float guidance = -1.0f;
    bool dype_on = false;
    int32_t dype_base_h = 0, dype_base_w = 0; /* 0 = auto (160 on FLUX.3, 64 on FLUX.2) */
    float dype_strength = 1.0f, dype_exp = 2.0f, dype_reset = 0.35f;
    float untwist_beta = 0.0f, untwist_hf = 1.0f;
    float detail_amount = 0.0f;
    float nag_scale = 0.0f, nag_tau = 2.5f, nag_alpha = 0.20f;
    int32_t neg_len_cap = 0, nag_pos_len = 0;
    float custom_shift_mu = 0.0f;
    ShiftMode shift_mode = kShiftAuto;
    int32_t fbc_max = 1;
    int32_t sol_keep_boundary = 1;
    int32_t lat_h = 64, lat_w = 64, txt_len = 77, steps = 4;
    int32_t vae_tile = 64, vae_overlap = 12, vae_sync_gn = 1;
    float vae_gn_alpha = 1.0f;
    bool euler_mode = false, prog_ramp = false, prog_sparge = false, vae_only = false, te_only = false;
    bool has_seed = false;
    uint64_t seed = 42ULL;
    struct RefSpec { std::string path; int32_t h = 0, w = 0; };
    std::vector<RefSpec> ref_specs;
    float ref_scale = 10.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--safetensors" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--verify-dump" && i + 1 < argc) dump_dir = argv[++i];
        else if (a == "--vae" && i + 1 < argc) vae_path = argv[++i];
        else if (a == "--vae-only") vae_only = true;
        else if (a == "--te-only") te_only = true;
        else if (a == "--te-model" && i + 1 < argc) te_model = argv[++i];
        else if (a == "--te-mode" && i + 1 < argc) te_mode_str = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_arg = argv[++i];
        else if (a == "--prompt-mask" && i + 1 < argc) prompt_mask_arg = argv[++i];
        else if (a == "--te-layers" && i + 1 < argc) te_layers_arg = argv[++i];
        else if (a == "--te-out-bin" && i + 1 < argc) te_out_bin = argv[++i];
        else if (a == "--latent-bin" && i + 1 < argc) latent_bin = argv[++i];
        else if (a == "--noise-bin" && i + 1 < argc) noise_bin = argv[++i];
        else if (a == "--init-latent" && i + 1 < argc) { init_lat_bin = argv[++i]; euler_mode = true; }
        else if (a == "--ref-latent" && i + 3 < argc) {
            RefSpec rs;
            rs.path = argv[++i];
            rs.h = atoi(argv[++i]);
            rs.w = atoi(argv[++i]);
            ref_specs.push_back(rs);
            euler_mode = true;
        }
        else if (a == "--ref-scale" && i + 1 < argc) ref_scale = static_cast<float>(atof(argv[++i]));
        else if (a == "--dype") dype_on = true;
        else if (a == "--dype-base" && i + 2 < argc) { dype_base_h = atoi(argv[++i]); dype_base_w = atoi(argv[++i]); dype_on = true; }
        else if (a == "--dype-strength" && i + 1 < argc) { dype_strength = static_cast<float>(atof(argv[++i])); dype_on = true; }
        else if (a == "--dype-exp" && i + 1 < argc) { dype_exp = static_cast<float>(atof(argv[++i])); dype_on = true; }
        else if (a == "--dype-reset" && i + 1 < argc) { dype_reset = static_cast<float>(atof(argv[++i])); dype_on = true; }
        else if (a == "--untwist" && i + 1 < argc) untwist_beta = static_cast<float>(atof(argv[++i]));
        else if (a == "--untwist-hf" && i + 1 < argc) untwist_hf = static_cast<float>(atof(argv[++i]));
        else if (a == "--save-ref-kv" && i + 1 < argc) save_ref_kv = argv[++i];
        else if (a == "--load-ref-kv" && i + 1 < argc) { load_ref_kv = argv[++i]; euler_mode = true; }
        else if (a == "--detail-daemon") { if (detail_amount == 0.0f) detail_amount = 0.03f; }
        else if (a == "--detail-amount" && i + 1 < argc) detail_amount = static_cast<float>(atof(argv[++i]));
        else if (a == "--detail-mask" && i + 1 < argc) detail_mask_bin = argv[++i];
        else if (a == "--neg-cond" && i + 1 < argc) neg_cond_bin = argv[++i];
        else if (a == "--neg-ids" && i + 1 < argc) neg_ids_arg = argv[++i];
        else if (a == "--neg-mask" && i + 1 < argc) neg_mask_arg = argv[++i];
        else if (a == "--neg-len" && i + 1 < argc) neg_len_cap = atoi(argv[++i]);
        else if (a == "--nag-scale" && i + 1 < argc) nag_scale = static_cast<float>(atof(argv[++i]));
        else if (a == "--nag-tau" && i + 1 < argc) nag_tau = static_cast<float>(atof(argv[++i]));
        else if (a == "--nag-alpha" && i + 1 < argc) nag_alpha = static_cast<float>(atof(argv[++i]));
        else if (a == "--nag-pos-len" && i + 1 < argc) nag_pos_len = atoi(argv[++i]);
        else if (a == "--diff-mask" && i + 1 < argc) { diff_mask_bin = argv[++i]; euler_mode = true; }
        else if (a == "--denoise" && i + 1 < argc) denoise = static_cast<float>(atof(argv[++i]));
        else if (a == "--guidance" && i + 1 < argc) guidance = static_cast<float>(atof(argv[++i]));
        else if (a == "--txt-bin" && i + 1 < argc) txt_bin = argv[++i];
        else if (a == "--save-latent" && i + 1 < argc) save_lat = argv[++i];
        else if (a == "--out-ppm" && i + 1 < argc) out_ppm = argv[++i];
        else if (a == "--out-png" && i + 1 < argc) out_png = argv[++i];
        else if (a == "--attn" && i + 1 < argc) attn_str = argv[++i];
        else if (a == "--sol-tau" && i + 1 < argc) sol_tau = static_cast<float>(atof(argv[++i]));
        else if (a == "--sparge-sim" && i + 1 < argc) sparge_sim = static_cast<float>(atof(argv[++i]));
        else if (a == "--sol-keep-boundary" && i + 1 < argc) sol_keep_boundary = atoi(argv[++i]);
        else if (a == "--fbc-thr" && i + 1 < argc) fbc_thr = static_cast<float>(atof(argv[++i]));
        else if (a == "--fbc-max" && i + 1 < argc) fbc_max = atoi(argv[++i]);
        else if (a == "--lat-h" && i + 1 < argc) lat_h = atoi(argv[++i]);
        else if (a == "--lat-w" && i + 1 < argc) lat_w = atoi(argv[++i]);
        else if (a == "--txt-len" && i + 1 < argc) txt_len = atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (a == "--vae-tile" && i + 1 < argc) vae_tile = atoi(argv[++i]);
        else if (a == "--vae-overlap" && i + 1 < argc) vae_overlap = atoi(argv[++i]);
        else if (a == "--vae-sync-gn" && i + 1 < argc) vae_sync_gn = atoi(argv[++i]);
        else if (a == "--vae-gn-alpha" && i + 1 < argc) vae_gn_alpha = static_cast<float>(atof(argv[++i]));
        else if (a == "--euler") euler_mode = true;
        else if (a == "--flux2-shift") { shift_mode = kShiftFlux2; euler_mode = true; }
        else if (a == "--flux3-shift") { shift_mode = kShiftFlux3; euler_mode = true; }
        else if (a == "--shift" && i + 1 < argc) { custom_shift_mu = static_cast<float>(atof(argv[++i])); shift_mode = kShiftCustom; euler_mode = true; }
        else if (a == "--prog-ramp") { prog_ramp = true; euler_mode = true; }
        else if (a == "--prog-sparge") { prog_sparge = true; euler_mode = true; }
        else if (a == "--seed" && i + 1 < argc) { has_seed = true; seed = strtoull(argv[++i], nullptr, 10); }
    }
    if (!vae_path.empty() && !vae_only && !te_only) euler_mode = true;
    if (!te_model.empty() && ckpt.empty() && !vae_only) te_only = true;

    int32_t te_mode = FDIT_TE_MODE_AUTO;
    if (te_mode_str == "auto") te_mode = FDIT_TE_MODE_AUTO;
    else if (te_mode_str == "resident") te_mode = FDIT_TE_MODE_RESIDENT;
    else if (te_mode_str == "stream") te_mode = FDIT_TE_MODE_STREAM;
    else { fprintf(stderr, "Unknown --te-mode '%s' (expected auto|resident|stream)\n", te_mode_str.c_str()); return 2; }

    if ((te_only && (te_model.empty() || prompt_ids_arg.empty())) ||
        (!vae_only && !te_only && ckpt.empty()) ||
        (vae_only && (vae_path.empty() || latent_bin.empty()))) {
        fprintf(stderr,
                "Usage:\n"
                "  DiT bench/E2E: %s --safetensors <model.safetensors> [--attn bf16|sage|sol|sparge]\n"
                "    [--sol-tau 0.50] [--sparge-sim 0.55] [--sol-keep-boundary 1] [--verify-dump <dir>]\n"
                "    [--euler] [--flux3-shift|--flux2-shift|--shift <mu>] [--prog-ramp|--prog-sparge] [--fbc-thr 0.0 --fbc-max 1]\n"
                "    [--noise-bin <x.bin>|--seed 42] [--init-latent <x0.bin> --denoise 0.55] [--guidance 4.0]\n"
                "    [--ref-latent <ref.bin> <lat_h> <lat_w> ...] [--ref-scale 10.0]\n"
                "    [--untwist 0.0 --untwist-hf 1.0] [--save-ref-kv <out.fditkv>] [--load-ref-kv <in.fditkv>]\n"
                "    [--dype [--dype-base 64 64 --dype-strength 1.0 --dype-exp 2.0 --dype-reset 0.35]]\n"
                "    [--detail-daemon | --detail-amount 0.03] [--detail-mask <hw.f32>]\n"
                "    [--neg-cond <neg.bin> | --neg-ids <ids.i32|csv>] [--nag-scale 6.0 --nag-tau 2.5 --nag-alpha 0.20]\n"
                "    [--diff-mask <hw.f32>]\n"
                "    [--txt-bin <txt.bin> | --te-model <qwen3.safetensors> --prompt-ids <ids.i32|csv>\n"
                "      [--prompt-mask <mask.u8|csv>] [--te-mode auto|resident|stream] [--te-layers 9,18,27] [--te-out-bin <out.bin>]]\n"
                "    [--save-latent <lat.bin>]\n"
                "    [--vae <flux2-vae.safetensors> --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1]\n"
                "    [--out-png <out.png>] [--out-ppm <out.ppm>] [--lat-h 64 --lat-w 64 --txt-len 77 --steps 4]\n"
                "  TE only:       %s --te-only --te-model <qwen3.safetensors> --prompt-ids <ids.i32|csv>\n"
                "    [--prompt-mask <mask.u8|csv>] [--te-mode auto|resident|stream] [--te-layers 9,18,27] [--te-out-bin <out.bin>]\n"
                "  VAE only:      %s --vae-only --vae <flux2-vae.safetensors> --latent-bin <lat.bin>\n"
                "    --lat-h 64 --lat-w 64 [--out-png <out.png>] [--out-ppm <out.ppm>]\n",
                argv[0], argv[0], argv[0]);
        return 2;
    }

    if (te_only) {
        std::vector<int32_t> pids, elayers;
        std::vector<uint8_t> pmask;
        if (!parse_i32_csv_or_bin(prompt_ids_arg, pids)) {
            fprintf(stderr, "Failed to parse --prompt-ids '%s'\n", prompt_ids_arg.c_str());
            return 2;
        }
        if (!prompt_mask_arg.empty()) {
            if (!parse_u8_csv_or_bin(prompt_mask_arg, pmask) || pmask.size() != pids.size()) {
                fprintf(stderr, "Failed to parse --prompt-mask '%s' (expected %zu bytes)\n",
                        prompt_mask_arg.c_str(), pids.size());
                return 2;
            }
        }
        if (!te_layers_arg.empty() && !parse_i32_csv_or_bin(te_layers_arg, elayers)) {
            fprintf(stderr, "Failed to parse --te-layers '%s'\n", te_layers_arg.c_str());
            return 2;
        }
        size_t f0 = 0, t0b = 0;
        cudaMemGetInfo(&f0, &t0b);
        fdit_qwen3_te_t* te = nullptr;
        int32_t trc = fdit_qwen3_te_create(
            te_model.c_str(), te_mode,
            elayers.empty() ? nullptr : elayers.data(),
            static_cast<int32_t>(elayers.size()), &te);
        if (trc != 0) {
            fprintf(stderr, "fdit_qwen3_te_create failed rc=%d\n", trc);
            return 1;
        }
        FditQwen3TeInfo ti{};
        fdit_qwen3_te_get_info(te, &ti);
        std::vector<uint8_t> hout(pids.size() * static_cast<size_t>(ti.out_dim) * 2u);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        trc = fdit_qwen3_te_encode_ids(
            te, pids.data(), pmask.empty() ? nullptr : pmask.data(),
            static_cast<int32_t>(pids.size()), hout.data(), /*out_is_device=*/0, s);
        if (trc != 0) {
            fprintf(stderr, "fdit_qwen3_te_encode_ids failed rc=%d\n", trc);
            cudaStreamDestroy(s); fdit_qwen3_te_destroy(te); return 1;
        }
        fdit_qwen3_te_get_info(te, &ti);
        size_t f1 = 0, t1b = 0;
        cudaMemGetInfo(&f1, &t1b);
        printf("[TE] load=%.1f ms encode=%.1f ms | mode=%s layers=%d/%d H=%d q=%d kv=%d inter=%d out_dim=%d seq=%zu | "
               "NVFP4=%d FP8=%d BF16=%d I8=%d W4A8=%d (hw_fp4=%d) | w_vram=%.1f MiB scr=%.1f MiB vram_delta=%.1f MiB\n",
               ti.load_ms, ti.encode_ms,
               ti.active_mode == FDIT_TE_MODE_STREAM ? "stream" : "resident",
               ti.num_layers_active, ti.num_layers_total,
               ti.hidden_size, ti.q_dim, ti.kv_dim, ti.intermediate_size, ti.out_dim, pids.size(),
               ti.nvfp4_linears, ti.fp8_linears, ti.bf16_linears, ti.int8_linears, ti.w4a8_linears, ti.native_nvfp4_hw,
               static_cast<double>(ti.weights_vram_bytes) / (1024.0 * 1024.0),
               static_cast<double>(ti.scratch_vram_bytes) / (1024.0 * 1024.0),
               static_cast<double>(static_cast<ptrdiff_t>(f0) - static_cast<ptrdiff_t>(f1)) / (1024.0 * 1024.0));
        if (!te_out_bin.empty()) {
            if (!write_bin(te_out_bin, hout.data(), hout.size())) {
                fprintf(stderr, "Failed to write --te-out-bin '%s'\n", te_out_bin.c_str());
                cudaStreamDestroy(s); fdit_qwen3_te_destroy(te); return 1;
            }
            printf("[SAVED] te %s (%zu bytes)\n", te_out_bin.c_str(), hout.size());
        }
        cudaStreamDestroy(s);
        fdit_qwen3_te_destroy(te);
        return 0;
    }

    if (lat_h <= 0 || lat_w <= 0 || lat_h > 1024 || lat_w > 1024) {
        fprintf(stderr, "Invalid latent size %dx%d (expected 1..1024)\n", lat_h, lat_w);
        return 2;
    }
    if (!vae_only && (steps <= 0 || txt_len <= 0)) {
        fprintf(stderr, "Invalid --steps (%d) or --txt-len (%d) (expected > 0)\n", steps, txt_len);
        return 2;
    }
    if (!isfinite(denoise) || denoise <= 0.0f || denoise > 1.0f) {
        fprintf(stderr, "Invalid --denoise (%.4f) (expected in (0, 1])\n", denoise);
        return 2;
    }
    if (shift_mode == kShiftCustom && (!isfinite(custom_shift_mu) || custom_shift_mu < 0.0f)) {
        fprintf(stderr, "Invalid --shift (%.4f) (expected finite >= 0.0)\n", custom_shift_mu);
        return 2;
    }
    if (guidance >= 0.0f && isfinite(guidance)) {
        char gbuf[32];
        snprintf(gbuf, sizeof(gbuf), "%.6g", static_cast<double>(guidance));
#ifdef _WIN32
        _putenv_s("FDIT_GUIDANCE", gbuf);
#else
        setenv("FDIT_GUIDANCE", gbuf, 1);
#endif
    }
    if (!vae_path.empty() && !dump_dir.empty()) {
        fprintf(stderr, "--vae cannot be combined with --verify-dump\n");
        return 2;
    }

    auto t_wall0 = std::chrono::steady_clock::now();
    double dit_free_ms = 0.0, vae_free_ms = 0.0, png_ms = 0.0;
    std::vector<uint8_t> final_lat_host;

    /* K-17d: RAII-guarded overlapped VAE preload. Declared AFTER vae_path so its
     * destructor (join + destroy) runs BEFORE ~vae_path(); captured vae_path stays alive. */
    struct VaePreloadState {
        std::thread thr;
        FditFlux2Vae* vae = nullptr;
        int32_t rc = 0;
        bool started = false;
        void join() { if (thr.joinable()) thr.join(); }
        ~VaePreloadState() {
            join();
            if (vae) { fdit_flux2_vae_destroy(vae); vae = nullptr; }
        }
    } vae_pre;

    if (!vae_only) {
        int32_t attn_mode = FDIT_ATTN_SAGE_INT8;
        if (attn_str == "bf16") attn_mode = FDIT_ATTN_BF16_FA2;
        else if (attn_str == "sage") attn_mode = FDIT_ATTN_SAGE_INT8;
        else if (attn_str == "sol") attn_mode = FDIT_ATTN_SAGE_INT8_SOL;
        else if (attn_str == "sparge") attn_mode = FDIT_ATTN_SAGE_INT8_SPARGE;
        else { fprintf(stderr, "Unknown --attn '%s'\n", attn_str.c_str()); return 2; }

        /* K-12b: overlap pure-host input prep (dump reads / noise+txt generation /
         * Euler BF16->FP32 latent conversion) with CUDA ctx init & fdit_flux3_create.
         * The preload thread makes ZERO CUDA calls; JoinGuard guarantees .join() on every
         * early error return so no detached thread outlives its captured locals. */
        std::vector<uint8_t> hx, htxt, href, hinit;
        std::vector<float> x_f32;
        int32_t pre_lat_h = lat_h, pre_lat_w = lat_w, pre_txt_len = txt_len;
        float pre_timestep = 1.0f, pre_next_sigma = 0.0f;
        bool preload_ok = true;
        std::string preload_err;
        std::thread preload_thr;
        struct JoinGuard {
            std::thread* t;
            ~JoinGuard() { if (t && t->joinable()) t->join(); }
        } join_guard{&preload_thr};

        preload_thr = std::thread([&]() {
            try {
                if (!dump_dir.empty()) {
                    FILE* mf = cli_fopen(dump_dir + "/meta.txt", "r");
                    if (!mf || fscanf(mf, "%d %d %d %f %f", &pre_lat_h, &pre_lat_w, &pre_txt_len, &pre_timestep, &pre_next_sigma) < 4) {
                        preload_err = "Failed to read " + dump_dir + "/meta.txt";
                        if (mf) fclose(mf);
                        preload_ok = false;
                        return;
                    }
                    fclose(mf);
                    if (!read_bin(dump_dir + "/x.bin", hx) ||
                        !read_bin(dump_dir + "/txt.bin", htxt) ||
                        !read_bin(dump_dir + "/ref_out.bin", href)) {
                        preload_err = "Failed to read x.bin / txt.bin / ref_out.bin in " + dump_dir;
                        preload_ok = false;
                        return;
                    }
                } else {
                    size_t x_elems = static_cast<size_t>(128) * static_cast<size_t>(pre_lat_h) * static_cast<size_t>(pre_lat_w);
                    if (!noise_bin.empty()) {
                        if (!read_bin(noise_bin, hx) || hx.size() != x_elems * 2u) {
                            preload_err = "Failed to read --noise-bin '" + noise_bin + "' (expected " + std::to_string(x_elems * 2u) + " bytes)";
                            preload_ok = false;
                            return;
                        }
                    } else if (has_seed || euler_mode) {
                        fill_gaussian_bf16(hx, x_elems, seed);
                    } else {
                        hx.assign(x_elems * 2u, 0x3cu);
                    }
                    if (!txt_bin.empty()) {
                        if (!read_bin(txt_bin, htxt)) {
                            preload_err = "Failed to read --txt-bin '" + txt_bin + "'";
                            preload_ok = false;
                            return;
                        }
                    }
                    if (euler_mode && dump_dir.empty()) {
                        x_f32.resize(x_elems);
                        if (!init_lat_bin.empty()) {
                            if (!read_bin(init_lat_bin, hinit) || hinit.size() != x_elems * 2u) {
                                preload_err = "Failed to read --init-latent '" + init_lat_bin + "' (expected " + std::to_string(x_elems * 2u) + " bytes)";
                                preload_ok = false;
                                return;
                            }
                        } else {
                            const __nv_bfloat16* x0p = reinterpret_cast<const __nv_bfloat16*>(hx.data());
                            for (size_t i = 0; i < x_elems; ++i) x_f32[i] = __bfloat162float(x0p[i]);
                        }
                    }
                }
            } catch (...) {
                preload_err = "Preload thread threw an exception";
                preload_ok = false;
            }
        });

        size_t free0 = 0, total0 = 0;
        cudaMemGetInfo(&free0, &total0);

        FditFlux3Engine* eng = nullptr;
        int32_t rc = fdit_flux3_create(ckpt.c_str(), &eng);
        if (rc != 0) {
            fprintf(stderr, "fdit_flux3_create failed: rc=%d\n", rc);
            return 1;
        }
        fdit_flux3_set_attn_mode(eng, attn_mode, sol_tau, sol_keep_boundary);
        fdit_flux3_set_sparge_sim(eng, sparge_sim);
        if (fbc_thr > 0.0f) fdit_flux3_set_fbc(eng, fbc_thr, fbc_max);
        if (dype_on) {
            fdit_flux3_set_dype(eng, 1, dype_base_h, dype_base_w, dype_strength, dype_exp, dype_reset);
        }
        if (untwist_beta > 0.0f) {
            fdit_flux2_set_ref_untwist(eng, untwist_beta, untwist_hf);
        }
        FditFlux3Stats st{};
        fdit_flux3_get_stats(eng, &st);
        printf("[LOAD] %.1f ms | arch=FLUX.%d | I8=%d W6A8=%d W4A8=%d NVFP4=%d BF16=%d | H=%d heads=%d depth=%d+%d txt_dim=%d flow_map=%d | attn=%s (tau=%.2f bnd=%d) | weights=%.1f MiB\n",
               st.load_ms, st.arch, st.i8_layers, st.w6a8_layers, st.w4a8_layers, st.nvfp4_layers, st.bf16_layers,
               st.hidden_size, st.num_heads, st.depth_early, st.depth_single, st.txt_in_dim, st.flow_map,
               attn_str.c_str(), sol_tau, sol_keep_boundary,
               static_cast<double>(st.weights_vram_bytes) / (1024.0 * 1024.0));

        preload_thr.join();
        if (!preload_ok) {
            fprintf(stderr, "%s\n", preload_err.c_str());
            fdit_flux3_destroy(eng);
            return 1;
        }
        float timestep = 1.0f, next_sigma = 0.0f;
        const bool use_native_te = (!te_model.empty() && dump_dir.empty());
        std::vector<int32_t> te_pids, te_elayers;
        std::vector<uint8_t> te_pmask;
        if (!dump_dir.empty()) {
            lat_h = pre_lat_h; lat_w = pre_lat_w; txt_len = pre_txt_len;
            timestep = pre_timestep; next_sigma = pre_next_sigma;
            printf("[VERIFY] dump=%s | lat=%dx%d (%dpx x %dpx) txt_len=%d t=%.6f next_t=%.6f\n",
                   dump_dir.c_str(), lat_h, lat_w, lat_h * 16, lat_w * 16, txt_len, timestep, next_sigma);
        } else if (use_native_te) {
            if (prompt_ids_arg.empty() || !parse_i32_csv_or_bin(prompt_ids_arg, te_pids)) {
                fprintf(stderr, "--te-model requires valid --prompt-ids <ids.i32|csv>\n");
                fdit_flux3_destroy(eng);
                return 2;
            }
            if (!prompt_mask_arg.empty() &&
                (!parse_u8_csv_or_bin(prompt_mask_arg, te_pmask) || te_pmask.size() != te_pids.size())) {
                fprintf(stderr, "Failed to parse --prompt-mask '%s' (expected %zu bytes)\n",
                        prompt_mask_arg.c_str(), te_pids.size());
                fdit_flux3_destroy(eng);
                return 2;
            }
            if (!te_layers_arg.empty() && !parse_i32_csv_or_bin(te_layers_arg, te_elayers)) {
                fprintf(stderr, "Failed to parse --te-layers '%s'\n", te_layers_arg.c_str());
                fdit_flux3_destroy(eng);
                return 2;
            }
            txt_len = static_cast<int32_t>(te_pids.size());
        } else {
            /* Validate/expand txt now that st.txt_in_dim is known. */
            size_t txt_bytes_exp = static_cast<size_t>(txt_len) * static_cast<size_t>(st.txt_in_dim) * 2u;
            if (!txt_bin.empty()) {
                size_t row_b = static_cast<size_t>(st.txt_in_dim) * 2u;
                if (htxt.size() == 0 || (htxt.size() % row_b) != 0) {
                    fprintf(stderr, "--txt-bin size %zu not divisible by row bytes %zu\n", htxt.size(), row_b);
                    fdit_flux3_destroy(eng);
                    return 1;
                }
                txt_len = static_cast<int32_t>(htxt.size() / row_b);
            } else {
                htxt.assign(txt_bytes_exp, 0x3cu);
            }
        }

        size_t x_elems = static_cast<size_t>(128) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
        size_t x_bytes = x_elems * 2u;
        const double eff_shift_mu = resolve_shift_mu(shift_mode, custom_shift_mu, st.flow_map, lat_h, lat_w, steps);
        if (euler_mode && dump_dir.empty()) {
            const char* sched_name =
                (shift_mode == kShiftFlux2) ? "flux2-shift" :
                (shift_mode == kShiftFlux3) ? "flux3-shift" :
                (shift_mode == kShiftCustom) ? ((eff_shift_mu > 0.0) ? "custom-shift" : "linear (forced)") :
                ((eff_shift_mu > 0.0) ? "flux3-shift (auto flow_map=1)" : "linear");
            printf("[SCHEDULE] %s | mu=%.5f | steps=%d denoise=%.3f\n", sched_name, eff_shift_mu, steps, denoise);
            if (!init_lat_bin.empty()) {
                const float sigma0 = apply_flux_shift(denoise, eff_shift_mu);
                const __nv_bfloat16* ip = reinterpret_cast<const __nv_bfloat16*>(hinit.data());
                const __nv_bfloat16* x0p = reinterpret_cast<const __nv_bfloat16*>(hx.data());
                __nv_bfloat16* dst_p = reinterpret_cast<__nv_bfloat16*>(hx.data());
                const float w_img = 1.0f - sigma0;
                const float w_eps = sigma0;
                for (size_t i = 0; i < x_elems; ++i) {
                    float v = w_img * __bfloat162float(ip[i]) + w_eps * __bfloat162float(x0p[i]);
                    x_f32[i] = v;
                    dst_p[i] = __float2bfloat16(v);
                }
            }
        }
        size_t txt_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(st.txt_in_dim) * 2u;
        void *dx = nullptr, *dtxt = nullptr, *dout = nullptr;
        if (cudaMalloc(&dx, x_bytes) != cudaSuccess ||
            cudaMalloc(&dtxt, txt_bytes) != cudaSuccess ||
            cudaMalloc(&dout, x_bytes) != cudaSuccess) {
            fprintf(stderr, "cudaMalloc failed for latent/txt\n");
            if (dx) cudaFree(dx);
            if (dtxt) cudaFree(dtxt);
            if (dout) cudaFree(dout);
            fdit_flux3_destroy(eng);
            return 1;
        }
        cudaStream_t stream = nullptr;
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        cudaMemcpyAsync(dx, hx.data(), x_bytes, cudaMemcpyHostToDevice, stream);

        if (use_native_te) {
            /* Phase S0-a: Live CO-RESIDENT zero-copy GPU encode (DiT stays resident in VRAM!). */
            size_t fv_pre_te = 0, tv_pre_te = 0;
            cudaMemGetInfo(&fv_pre_te, &tv_pre_te);
            fdit_qwen3_te_t* te = nullptr;
            int32_t trc = fdit_qwen3_te_create(
                te_model.c_str(), te_mode,
                te_elayers.empty() ? nullptr : te_elayers.data(),
                static_cast<int32_t>(te_elayers.size()), &te);
            if (trc != 0) {
                fprintf(stderr, "fdit_qwen3_te_create failed rc=%d\n", trc);
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            FditQwen3TeInfo ti{};
            fdit_qwen3_te_get_info(te, &ti);
            if (ti.out_dim != st.txt_in_dim) {
                fprintf(stderr, "TE out_dim (%d) != DiT txt_in_dim (%d)\n", ti.out_dim, st.txt_in_dim);
                fdit_qwen3_te_destroy(te);
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            trc = fdit_qwen3_te_encode_ids(
                te, te_pids.data(), te_pmask.empty() ? nullptr : te_pmask.data(),
                txt_len, dtxt, /*out_is_device=*/1, stream);
            if (trc != 0) {
                fprintf(stderr, "fdit_qwen3_te_encode_ids failed rc=%d\n", trc);
                fdit_qwen3_te_destroy(te);
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            fdit_qwen3_te_get_info(te, &ti);
            size_t fv_in_te = 0, tv_in_te = 0;
            cudaMemGetInfo(&fv_in_te, &tv_in_te);
            printf("[TE CO-RESIDENT] mode=%s layers=%d/%d seq=%d load=%.1f ms encode=%.1f ms | "
                   "te_delta=%.1f MiB total_vram=%.1f MiB\n",
                   ti.active_mode == FDIT_TE_MODE_STREAM ? "stream" : "resident",
                   ti.num_layers_active, ti.num_layers_total, txt_len,
                   ti.load_ms, ti.encode_ms,
                   static_cast<double>(static_cast<ptrdiff_t>(fv_pre_te) - static_cast<ptrdiff_t>(fv_in_te)) / (1024.0 * 1024.0),
                   static_cast<double>(tv_in_te - fv_in_te) / (1024.0 * 1024.0));
            if (!te_out_bin.empty()) {
                std::vector<uint8_t> hsave(txt_bytes);
                cudaMemcpy(hsave.data(), dtxt, txt_bytes, cudaMemcpyDeviceToHost);
                (void)write_bin(te_out_bin, hsave.data(), hsave.size());
            }
            if (!neg_ids_arg.empty()) {
                std::vector<int32_t> npids;
                std::vector<uint8_t> npmask;
                if (!parse_i32_csv_or_bin(neg_ids_arg, npids)) {
                    fprintf(stderr, "Failed to parse --neg-ids '%s'\n", neg_ids_arg.c_str());
                    fdit_qwen3_te_destroy(te);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 2;
                }
                if (!neg_mask_arg.empty() &&
                    (!parse_u8_csv_or_bin(neg_mask_arg, npmask) || npmask.size() != npids.size())) {
                    fprintf(stderr, "Failed to parse --neg-mask '%s'\n", neg_mask_arg.c_str());
                    fdit_qwen3_te_destroy(te);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 2;
                }
                std::vector<uint8_t> hneg(npids.size() * static_cast<size_t>(st.txt_in_dim) * 2u);
                trc = fdit_qwen3_te_encode_ids(
                    te, npids.data(), npmask.empty() ? nullptr : npmask.data(),
                    static_cast<int32_t>(npids.size()), hneg.data(), /*out_is_device=*/0, stream);
                if (trc != 0) {
                    fprintf(stderr, "NAG negative TE encode failed rc=%d\n", trc);
                    fdit_qwen3_te_destroy(te);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                int32_t eff_neg = static_cast<int32_t>(npids.size());
                if (!npmask.empty()) {
                    int32_t v = 0;
                    for (uint8_t b : npmask) if (b) ++v;
                    if (v > 0) eff_neg = v;
                }
                if (neg_len_cap > 0 && neg_len_cap < eff_neg) eff_neg = neg_len_cap;
                if (nag_pos_len <= 0 && !te_pmask.empty()) {
                    int32_t pv = 0;
                    for (uint8_t b : te_pmask) if (b) ++pv;
                    if (pv > 0) nag_pos_len = pv;
                }
                const float sc_use = (nag_scale > 1.0f) ? nag_scale : 6.0f;
                int32_t nrc = fdit_flux2_set_nag(eng, hneg.data(), eff_neg, 0, sc_use, nag_tau, nag_alpha, nag_pos_len, stream);
                if (nrc != 0) {
                    fprintf(stderr, "fdit_flux2_set_nag failed rc=%d\n", nrc);
                    fdit_qwen3_te_destroy(te);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                printf("[NAG] active (native TE) n_neg=%d n_pos=%d scale=%.2f tau=%.2f alpha=%.2f\n",
                       eff_neg, nag_pos_len, sc_use, nag_tau, nag_alpha);
            }
            fdit_qwen3_te_destroy(te);
        } else {
            cudaMemcpyAsync(dtxt, htxt.data(), txt_bytes, cudaMemcpyHostToDevice, stream);
        }

        if (!neg_cond_bin.empty() && neg_ids_arg.empty()) {
            std::vector<uint8_t> hneg;
            const size_t row_b = static_cast<size_t>(st.txt_in_dim) * 2u;
            if (!read_bin(neg_cond_bin, hneg) || hneg.empty() || (hneg.size() % row_b) != 0) {
                fprintf(stderr, "Failed to read --neg-cond '%s'\n", neg_cond_bin.c_str());
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            int32_t eff_neg = static_cast<int32_t>(hneg.size() / row_b);
            if (neg_len_cap > 0 && neg_len_cap < eff_neg) eff_neg = neg_len_cap;
            const float sc_use = (nag_scale > 1.0f) ? nag_scale : 6.0f;
            int32_t nrc = fdit_flux2_set_nag(eng, hneg.data(), eff_neg, 0, sc_use, nag_tau, nag_alpha, nag_pos_len, stream);
            if (nrc != 0) {
                fprintf(stderr, "fdit_flux2_set_nag failed rc=%d\n", nrc);
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            printf("[NAG] active n_neg=%d n_pos=%d scale=%.2f tau=%.2f alpha=%.2f\n",
                   eff_neg, nag_pos_len, sc_use, nag_tau, nag_alpha);
        }

        /* Phase L-1a: Optional FLUX.2 multi-reference causal KV-cache prefill (before VAE preload check!). */
        if (!ref_specs.empty()) {
            std::vector<std::vector<uint8_t>> ref_bufs(ref_specs.size());
            std::vector<const void*> ref_ptrs(ref_specs.size(), nullptr);
            std::vector<int32_t> ref_hs(ref_specs.size(), 0), ref_ws(ref_specs.size(), 0);
            int32_t total_ref_tok = 0;
            for (size_t ri = 0; ri < ref_specs.size(); ++ri) {
                if (ref_specs[ri].h <= 0 || ref_specs[ri].w <= 0 ||
                    ref_specs[ri].h > 1024 || ref_specs[ri].w > 1024) {
                    fprintf(stderr, "Invalid --ref-latent dimensions %dx%d\n", ref_specs[ri].h, ref_specs[ri].w);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                size_t exp_b = static_cast<size_t>(128) * static_cast<size_t>(ref_specs[ri].h) *
                               static_cast<size_t>(ref_specs[ri].w) * 2u;
                if (!read_bin(ref_specs[ri].path, ref_bufs[ri]) || ref_bufs[ri].size() != exp_b) {
                    fprintf(stderr, "Failed to read --ref-latent '%s' (expected %zu bytes)\n",
                            ref_specs[ri].path.c_str(), exp_b);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                ref_ptrs[ri] = ref_bufs[ri].data();
                ref_hs[ri] = ref_specs[ri].h;
                ref_ws[ri] = ref_specs[ri].w;
                total_ref_tok += ref_specs[ri].h * ref_specs[ri].w;
            }
            auto t_kv0 = std::chrono::steady_clock::now();
            int32_t krc = fdit_flux2_set_ref_latents(
                eng, ref_ptrs.data(), ref_hs.data(), ref_ws.data(),
                static_cast<int32_t>(ref_specs.size()), /*is_device_ptr=*/0, ref_scale, stream);
            double kv_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_kv0).count();
            if (krc != 0) {
                fprintf(stderr, "fdit_flux2_set_ref_latents failed: rc=%d\n", krc);
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            size_t fv_kv = 0, tv_kv = 0;
            cudaMemGetInfo(&fv_kv, &tv_kv);
            printf("[REF KV] refs=%zu tokens=%d scale=%.2f untwist=%.2f(hf=%.2f) prefill=%.1f ms | vram_used=%.1f MiB\n",
                   ref_specs.size(), total_ref_tok, ref_scale, untwist_beta, untwist_hf, kv_ms,
                   static_cast<double>(tv_kv - fv_kv) / (1024.0 * 1024.0));
            if (!save_ref_kv.empty()) {
                auto ts0 = std::chrono::steady_clock::now();
                int32_t src_kv = fdit_flux2_save_ref_kv(eng, save_ref_kv.c_str());
                double sm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                if (src_kv != 0) {
                    fprintf(stderr, "fdit_flux2_save_ref_kv('%s') failed rc=%d\n", save_ref_kv.c_str(), src_kv);
                    cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                printf("[REF KV SAVED] %s (%.1f ms)\n", save_ref_kv.c_str(), sm);
            }
        } else if (!load_ref_kv.empty()) {
            auto tl0 = std::chrono::steady_clock::now();
            int32_t lrc = fdit_flux2_load_ref_kv(eng, load_ref_kv.c_str(), stream);
            double lm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            if (lrc != 0) {
                fprintf(stderr, "fdit_flux2_load_ref_kv('%s') failed rc=%d\n", load_ref_kv.c_str(), lrc);
                cudaStreamDestroy(stream); cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng); return 1;
            }
            size_t fv_kv = 0, tv_kv = 0;
            cudaMemGetInfo(&fv_kv, &tv_kv);
            printf("[REF KV LOADED] %s (%.1f ms) | vram_used=%.1f MiB\n",
                   load_ref_kv.c_str(), lm, static_cast<double>(tv_kv - fv_kv) / (1024.0 * 1024.0));
        }

        /* K-17d: overlap VAE weight load (~95 MiB, zero scratch) behind the Euler loop.
         * Only when >= 2 GiB free so low-VRAM zero-swap behavior is preserved. */
        if (!vae_path.empty() && euler_mode && dump_dir.empty() && !cli_no_preload_vae()) {
            size_t fv_pre = 0, tv_pre = 0;
            int cur_dev = 0;
            cudaGetDevice(&cur_dev);
            cudaMemGetInfo(&fv_pre, &tv_pre);
            if (fv_pre >= (2ULL << 30)) {
                try {
                    vae_pre.thr = std::thread([cur_dev, &vae_path, &vae_pre]() {
                        cudaSetDevice(cur_dev);
                        vae_pre.rc = fdit_flux2_vae_create(vae_path.c_str(), &vae_pre.vae);
                    });
                    vae_pre.started = true;
                } catch (...) {
                    vae_pre.started = false;
                }
            }
        }

        if (euler_mode && dump_dir.empty()) {

            /* GPU-resident FP32 latent: one H2D before step 0, no per-step PCIe round-trips. */
            float* dx_f32 = nullptr;
            void *dx_src = nullptr, *dnoise = nullptr, *dout_det = nullptr;
            float *ddiff_mask = nullptr, *ddet_mask = nullptr;
            const int32_t hw = lat_h * lat_w;
            auto free_euler_aux = [&]() {
                if (dx_f32) cudaFree(dx_f32);
                if (dx_src) cudaFree(dx_src);
                if (dnoise) cudaFree(dnoise);
                if (dout_det) cudaFree(dout_det);
                if (ddiff_mask) cudaFree(ddiff_mask);
                if (ddet_mask) cudaFree(ddet_mask);
            };
            if (cudaMalloc(&dx_f32, x_elems * sizeof(float)) != cudaSuccess) {
                fprintf(stderr, "cudaMalloc failed for dx_f32\n");
                cudaStreamDestroy(stream);
                cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng);
                return 1;
            }
            if (!diff_mask_bin.empty()) {
                if (init_lat_bin.empty()) {
                    fprintf(stderr, "--diff-mask requires --init-latent <x0.bin>\n");
                    free_euler_aux(); cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 2;
                }
                std::vector<uint8_t> hm, hinit_diff, hnoi;
                const size_t mb = static_cast<size_t>(hw) * sizeof(float);
                if (!read_bin(diff_mask_bin, hm) || hm.size() != mb ||
                    !read_bin(init_lat_bin, hinit_diff) || hinit_diff.size() != x_bytes) {
                    fprintf(stderr, "Failed to read --diff-mask (%zu B) or --init-latent\n", mb);
                    free_euler_aux(); cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                if (!noise_bin.empty()) {
                    if (!read_bin(noise_bin, hnoi) || hnoi.size() != x_bytes) {
                        free_euler_aux(); cudaStreamDestroy(stream);
                        cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                        fdit_flux3_destroy(eng); return 1;
                    }
                } else {
                    fill_gaussian_bf16(hnoi, x_elems, seed);
                }
                if (cudaMalloc(&ddiff_mask, mb) != cudaSuccess ||
                    cudaMalloc(&dx_src, x_bytes) != cudaSuccess ||
                    cudaMalloc(&dnoise, x_bytes) != cudaSuccess) {
                    free_euler_aux(); cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                cudaMemcpyAsync(ddiff_mask, hm.data(), mb, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(dx_src, hinit_diff.data(), x_bytes, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(dnoise, hnoi.data(), x_bytes, cudaMemcpyHostToDevice, stream);
                /* Initialize x_f32 = (1 - sigma0)*x_src + sigma0*eps when diff_mask used at denoise=1.0 too. */
                if (denoise == 1.0f) {
                    const __nv_bfloat16* np = reinterpret_cast<const __nv_bfloat16*>(hnoi.data());
                    for (size_t i = 0; i < x_elems; ++i) x_f32[i] = __bfloat162float(np[i]);
                    cudaMemcpyAsync(dx, hnoi.data(), x_bytes, cudaMemcpyHostToDevice, stream);
                }
            }
            if (!detail_mask_bin.empty() && detail_amount != 0.0f) {
                std::vector<uint8_t> hm;
                const size_t mb = static_cast<size_t>(hw) * sizeof(float);
                if (!read_bin(detail_mask_bin, hm) || hm.size() != mb ||
                    cudaMalloc(&ddet_mask, mb) != cudaSuccess ||
                    cudaMalloc(&dout_det, x_bytes) != cudaSuccess) {
                    fprintf(stderr, "Failed to read/alloc --detail-mask '%s'\n", detail_mask_bin.c_str());
                    free_euler_aux(); cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng); return 1;
                }
                cudaMemcpyAsync(ddet_mask, hm.data(), mb, cudaMemcpyHostToDevice, stream);
            }
            cudaMemcpyAsync(dx_f32, x_f32.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice, stream);

            auto t_dit0 = std::chrono::steady_clock::now();
            const float max_dd = (steps <= 8) ? 0.04f : 0.08f;
            for (int s = 0; s < steps; ++s) {
                float u_sig = (denoise == 1.0f)
                    ? (1.0f - static_cast<float>(s) / static_cast<float>(steps))
                    : (denoise * (1.0f - static_cast<float>(s) / static_cast<float>(steps)));
                float u_nxt = (denoise == 1.0f)
                    ? (1.0f - static_cast<float>(s + 1) / static_cast<float>(steps))
                    : (denoise * (1.0f - static_cast<float>(s + 1) / static_cast<float>(steps)));
                float sig = apply_flux_shift(u_sig, eff_shift_mu);
                float nxt = apply_flux_shift(u_nxt, eff_shift_mu);
                /* Clamped Detail Daemon: mid steps only (delta=0 at s==0 and s==steps-1!). */
                float dd = 0.0f;
                if (detail_amount != 0.0f && isfinite(detail_amount) && steps >= 3 && s > 0 && s < steps - 1) {
                    const float bell = sinf(3.14159265f * static_cast<float>(s) / static_cast<float>(steps - 1));
                    dd = detail_amount * bell;
                    if (dd > max_dd) dd = max_dd;
                    if (dd < -max_dd) dd = -max_dd;
                }
                float sig_q = sig - dd;
                if (sig_q < 0.001f) sig_q = 0.001f;
                if (sig_q > 0.9999f && sig < 1.0f) sig_q = 0.9999f;
                if (dd == 0.0f) sig_q = sig;

                if (prog_ramp || prog_sparge) {
                    if (s == 0) {
                        fdit_flux3_set_attn_mode(eng, FDIT_ATTN_SAGE_INT8, 0.0f, sol_keep_boundary);
                    } else {
                        float frac = static_cast<float>(s - 1) / static_cast<float>((steps > 2) ? (steps - 2) : 1);
                        float tau_i = -0.50f + 1.00f * frac;
                        int32_t m_i = prog_sparge ? FDIT_ATTN_SAGE_INT8_SPARGE : FDIT_ATTN_SAGE_INT8_SOL;
                        fdit_flux3_set_attn_mode(eng, m_i, tau_i, sol_keep_boundary);
                    }
                }
                /* Force final step dense when FBC is active to sharpen fine detail */
                if (fbc_thr > 0.0f) {
                    fdit_flux3_set_fbc(eng, (s == steps - 1) ? 0.0f : fbc_thr, fbc_max);
                }
                const bool masked_dd = (dd != 0.0f && ddet_mask != nullptr && dout_det != nullptr);
                rc = fdit_flux3_forward(eng, dx, lat_h, lat_w, masked_dd ? sig : sig_q, nxt,
                                        (s == 0) ? dtxt : nullptr, txt_len, (s > 0) ? 1 : 0, dout, stream);
                if (rc == 0 && masked_dd) {
                    rc = fdit_flux3_forward(eng, dx, lat_h, lat_w, sig_q, nxt,
                                            nullptr, txt_len, 1, dout_det, stream);
                }
                if (rc != 0) {
                    fprintf(stderr, "Euler step %d failed rc=%d\n", s, rc);
                    free_euler_aux(); cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng);
                    return 1;
                }
                float dt = nxt - sig;
                int erc = (ddiff_mask != nullptr || masked_dd)
                    ? fdit_euler_step_masked_f32_bf16(
                          dx_f32, dout, masked_dd ? dout_det : nullptr, masked_dd ? ddet_mask : nullptr,
                          dx_src, dnoise, ddiff_mask, dx, dt, nxt, 128, hw, stream)
                    : fdit_euler_step_f32_bf16(dx_f32, dout, dx, dt, static_cast<int64_t>(x_elems), stream);
                if (erc != 0) {
                    fprintf(stderr, "Euler step %d fused update failed erc=%d\n", s, erc);
                    free_euler_aux(); cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng);
                    return 1;
                }
                fdit_flux3_get_stats(eng, &st);
                printf("[EULER %d/%d] sigma=%.4f->%.4f%s | %.2f ms%s\n",
                       s + 1, steps, sig, nxt,
                       (dd != 0.0f) ? " (dd)" : "",
                       st.forward_ms,
                       (s == 0) ? " (incl. txt)" : "");
            }
            double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
            printf("[DIT TOTAL] %.1f ms (%d steps, fbc_skips=%d) | scratch=%.1f MiB\n",
                   dit_ms, steps, fdit_flux3_get_fbc_skips(eng),
                   static_cast<double>(st.scratch_vram_bytes) / (1024.0 * 1024.0));
            /* Single final D2H of the GPU bf16 latent. */
            final_lat_host.resize(x_bytes);
            cudaMemcpyAsync(final_lat_host.data(), dx, x_bytes, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            free_euler_aux();
            if (!save_lat.empty()) {
                if (!write_bin(save_lat, final_lat_host.data(), final_lat_host.size())) {
                    fprintf(stderr, "Failed to write --save-latent '%s'\n", save_lat.c_str());
                } else {
                    printf("[SAVED] latent %s (%zu bytes)\n", save_lat.c_str(), final_lat_host.size());
                }
            }
        } else {
            /* Step 0 (includes txt_mode_blocks 5L + cuBLASLt heuristic warmup) */
            rc = fdit_flux3_forward(eng, dx, lat_h, lat_w, timestep, next_sigma, dtxt, txt_len, 0, dout, stream);
            if (rc != 0) {
                fprintf(stderr, "fdit_flux3_forward step 0 failed: rc=%d\n", rc);
                cudaStreamDestroy(stream);
                cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                fdit_flux3_destroy(eng);
                return 1;
            }
            fdit_flux3_get_stats(eng, &st);
            printf("[STEP 0] %.2f ms (txt_early=%.2f ms) | scratch=%.1f MiB\n",
                   st.forward_ms, st.preprocess_txt_ms,
                   static_cast<double>(st.scratch_vram_bytes) / (1024.0 * 1024.0));

            if (!href.empty()) {
                std::vector<__nv_bfloat16> hgot(x_elems), hrf(x_elems);
                cudaMemcpy(hgot.data(), dout, x_bytes, cudaMemcpyDeviceToHost);
                memcpy(hrf.data(), href.data(), x_bytes);
                double dot = 0, na = 0, nb = 0, nd = 0, max_abs = 0;
                for (size_t i = 0; i < hgot.size(); ++i) {
                    double a = __bfloat162float(hrf[i]);
                    double b = __bfloat162float(hgot[i]);
                    double d = a - b;
                    dot += a * b; na += a * a; nb += b * b; nd += d * d;
                    if (fabs(d) > max_abs) max_abs = fabs(d);
                }
                double cosv = dot / sqrt(fmax(na * nb, 1e-30));
                double rel = sqrt(nd) / sqrt(fmax(na, 1e-30));
                double rmse = sqrt(nd / static_cast<double>(hgot.size()));
                printf("[PARITY vs PyTorch FLUX.%d] cosine=%.6f | rel_frob=%.6f | rmse=%.6f | max_abs=%.6f\n",
                       st.arch, cosv, rel, rmse, max_abs);
            }

            double sum_ms = 0.0;
            for (int s = 1; s < steps; ++s) {
                rc = fdit_flux3_forward(eng, dx, lat_h, lat_w, timestep, next_sigma, nullptr, txt_len, 1, dout, stream);
                if (rc != 0) {
                    fprintf(stderr, "step %d failed rc=%d\n", s, rc);
                    cudaStreamDestroy(stream);
                    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
                    fdit_flux3_destroy(eng);
                    return 1;
                }
                fdit_flux3_get_stats(eng, &st);
                printf("[STEP %d] %.2f ms\n", s, st.forward_ms);
                sum_ms += st.forward_ms;
            }
            if (steps > 1) {
                printf("[STEADY] %.2f ms/step (avg of %d steps, ZERO Python/PyTorch!)\n", sum_ms / (steps - 1), steps - 1);
            }
        }

        size_t free1 = 0, total1 = 0;
        cudaMemGetInfo(&free1, &total1);
        printf("[DIT VRAM] used=%.1f MiB / total=%.1f MiB (delta=%.1f MiB vs start)\n",
               static_cast<double>(total1 - free1) / (1024.0 * 1024.0),
               static_cast<double>(total1) / (1024.0 * 1024.0),
               static_cast<double>(free0 - free1) / (1024.0 * 1024.0));


        /* Strict 2-stage zero-swap: destroy DiT engine & buffers BEFORE loading VAE! */
        auto t_dit_free = std::chrono::steady_clock::now();
        cudaStreamDestroy(stream);
        cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
        fdit_flux3_destroy(eng);
        dit_free_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit_free).count();
    } else {
        size_t exp_b = static_cast<size_t>(128) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w) * 2u;
        if (!read_bin(latent_bin, final_lat_host) || final_lat_host.size() != exp_b) {
            fprintf(stderr, "Failed to read --latent-bin '%s' (expected %zu bytes)\n", latent_bin.c_str(), exp_b);
            return 1;
        }
    }


    if (!vae_path.empty()) {
        FditFlux2Vae* vae = nullptr;
        int32_t vrc = 0;
        if (vae_pre.started) {
            vae_pre.join();
            vae = vae_pre.vae; vae_pre.vae = nullptr; vrc = vae_pre.rc;
        } else {
            vrc = fdit_flux2_vae_create(vae_path.c_str(), &vae);
        }
        if (vrc != 0) {
            fprintf(stderr, "fdit_flux2_vae_create failed: rc=%d\n", vrc);
            return 1;
        }
        int32_t out_h = lat_h * 16, out_w = lat_w * 16;
        std::unique_ptr<uint8_t[]> rgb(new uint8_t[static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3u]);
        cudaStream_t vstream = nullptr;
        cudaStreamCreateWithFlags(&vstream, cudaStreamNonBlocking);
        vrc = fdit_flux2_vae_decode_hann_rgb8(
            vae, final_lat_host.data(), /*is_device_ptr=*/0,
            lat_h, lat_w, vae_tile, vae_overlap, vae_sync_gn, vae_gn_alpha, rgb.get(), vstream);
        cudaStreamDestroy(vstream);
        if (vrc != 0) {
            fprintf(stderr, "fdit_flux2_vae_decode_hann_rgb8 failed: rc=%d\n", vrc);
            fdit_flux2_vae_destroy(vae);
            return 1;
        }
        FditFlux2VaeStats vst{};
        fdit_flux2_vae_get_stats(vae, &vst);
        size_t fv = 0, tv = 0;
        cudaMemGetInfo(&fv, &tv);
        printf("[VAE] %dx%d | tiles=%dx%d (tile=%d ov=%d sync_gn=%d) | load=%.1f ms dec=%.1f ms | w=%.1fM scr=%.1fM used=%.1f MiB\n",
               out_w, out_h, vst.tiles_x, vst.tiles_y, vst.tile_latent, vst.overlap_latent, vst.sync_groupnorm,
               vst.load_ms, vst.decode_ms,
               static_cast<double>(vst.weights_vram_bytes) / (1024.0 * 1024.0),
               static_cast<double>(vst.scratch_vram_bytes) / (1024.0 * 1024.0),
               static_cast<double>(tv - fv) / (1024.0 * 1024.0));
        /* K-17d: overlap VAE destroy (~2.6-5.4 ms) behind PNG/PPM host writes. */
        std::thread vfree_thr;
        struct JoinGuard { std::thread* t; ~JoinGuard() { if (t && t->joinable()) t->join(); } } vfree_guard{&vfree_thr};
        bool vfree_async = false;
        if ((!out_png.empty() || !out_ppm.empty()) && !cli_no_preload_vae()) {
            int cur_dev = 0;
            cudaGetDevice(&cur_dev);
            try {
                vfree_thr = std::thread([cur_dev, vae, &vae_free_ms]() {
                    cudaSetDevice(cur_dev);
                    auto t0 = std::chrono::steady_clock::now();
                    fdit_flux2_vae_destroy(vae);
                    vae_free_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                });
                vfree_async = true;
            } catch (...) { vfree_async = false; }
        }
        if (!vfree_async) {
            auto t_vae_free = std::chrono::steady_clock::now();
            fdit_flux2_vae_destroy(vae);
            vae_free_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vae_free).count();
        }

        if (!out_ppm.empty()) {
            if (!write_ppm_rgb8(out_ppm, rgb.get(), out_w, out_h)) {
                fprintf(stderr, "Failed to write PPM '%s'\n", out_ppm.c_str());
                return 1;
            }
            printf("[OUT] PPM %s (%dx%d)\n", out_ppm.c_str(), out_w, out_h);
        }
        if (!out_png.empty()) {
            auto t_png = std::chrono::steady_clock::now();
            bool png_ok = write_png_rgb8(out_png, rgb.get(), out_w, out_h);
            png_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_png).count();
            if (!png_ok) {
                fprintf(stderr, "Failed to write PNG '%s'\n", out_png.c_str());
                return 1;
            }
            printf("[OUT] PNG %s (%dx%d, zero-dep RFC-2083)\n", out_png.c_str(), out_w, out_h);
        }
        if (vfree_thr.joinable()) vfree_thr.join(); /* join before reading vae_free_ms (no data race) */
        printf("[TIMING] dit_free=%.1f ms vae_free=%.1f ms png=%.1f ms\n", dit_free_ms, vae_free_ms, png_ms);
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();
        printf("[E2E WALL] %.1f ms (ZERO Python / ZERO PyTorch / ZERO cuDNN!)\n", wall_ms);
    }
    return 0;
}
