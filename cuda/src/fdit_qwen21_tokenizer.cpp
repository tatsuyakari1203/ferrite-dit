/* FD-Q21-W5d — Zero-dependency pure-C++17 Qwen2.5/Qwen3-VL byte-level BPE tokenizer +
 * Qwen-Image-2.1 chat template & vision-span packer. Matches HF Qwen2Tokenizer on
 * /home/kari/ComfyUI/comfy/text_encoders/qwen25_tokenizer/ bit-for-bit and mirrors the W4
 * fdit_qwen3vl_te.cu vision-grid sizing exactly. No Python / no PyTorch / no external JSON or
 * regex libraries; hand-written UTF-8 scanner + strict JSON parser + GPT-2-style pre-tokenizer.
 *
 * HYGIENE: every internal helper lives in an anonymous namespace (internal linkage), so the
 * object exports EXACTLY the five FDIT_API 'T' symbols under `nm -g --defined-only`. */

#include "fdit_qwen21_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/* Opaque handle definition (matches the header typedef; single translation unit). */
struct FditQwen21Tokenizer {
    std::unordered_map<std::string, int32_t> vocab;               /* token string -> id          */
    std::unordered_map<std::string, uint32_t> ranks;              /* "a b" pair key -> rank      */
    std::vector<std::pair<std::string, int32_t>> specials;        /* added tokens, longest first */
    uint32_t b2u[256];                                            /* GPT-2 bytes_to_unicode      */
};

namespace {

using std::size_t;

constexpr size_t kMaxFileBytes = static_cast<size_t>(64u) * 1024u * 1024u; /* bounded reads */

/* ------------------------------------------------------------------ */
/* UTF-8 helpers                                                       */
/* ------------------------------------------------------------------ */

/* Append one code point as UTF-8 (callers pass non-surrogate values <= 0x10FFFF). */
static void utf8_append_cp(std::string* out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

/* Encode one code point into buf (>= 4 bytes available); returns the byte length. */
static size_t utf8_encode_cp(char* buf, uint32_t cp) {
    if (cp <= 0x7Fu) { buf[0] = static_cast<char>(cp); return 1; }
    if (cp <= 0x7FFu) {
        buf[0] = static_cast<char>(0xC0u | (cp >> 6));
        buf[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        buf[0] = static_cast<char>(0xE0u | (cp >> 12));
        buf[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 3;
    }
    buf[0] = static_cast<char>(0xF0u | (cp >> 18));
    buf[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
    buf[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    buf[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 4;
}

/* Decode the UTF-8 sequence at byte offset i of s[0..n). Sets *cp and returns the consumed
 * byte length. Malformed / truncated / surrogate / over-long sequences fall back to U+FFFD
 * with length 1 ('replace'-style invalid-byte fallback). */
static size_t utf8_decode_at(const char* s, size_t n, size_t i, uint32_t* cp) {
    if (i >= n) { *cp = 0xFFFDu; return 1; }
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) { *cp = b0; return 1; }
    size_t need = 0;
    uint32_t val = 0;
    if ((b0 & 0xE0u) == 0xC0u)      { need = 2; val = b0 & 0x1Fu; }
    else if ((b0 & 0xF0u) == 0xE0u) { need = 3; val = b0 & 0x0Fu; }
    else if ((b0 & 0xF8u) == 0xF0u) { need = 4; val = b0 & 0x07u; }
    else { *cp = 0xFFFDu; return 1; }
    if (i + need > n) { *cp = 0xFFFDu; return 1; }
    for (size_t k = 1; k < need; ++k) {
        const auto bk = static_cast<unsigned char>(s[i + k]);
        if ((bk & 0xC0u) != 0x80u) { *cp = 0xFFFDu; return 1; }
        val = (val << 6) | (bk & 0x3Fu);
    }
    /* Reject over-long forms, surrogates and out-of-range code points. */
    if (need == 2 && val < 0x80u)     { *cp = 0xFFFDu; return 1; }
    if (need == 3 && val < 0x800u)    { *cp = 0xFFFDu; return 1; }
    if (need == 4 && val < 0x10000u)  { *cp = 0xFFFDu; return 1; }
    if (val >= 0xD800u && val <= 0xDFFFu) { *cp = 0xFFFDu; return 1; }
    if (val > 0x10FFFFu)              { *cp = 0xFFFDu; return 1; }
    *cp = val;
    return need;
}

/* ------------------------------------------------------------------ */
/* Curated Unicode class tables (\p{L}, \p{N}, \s coverage)            */
/* ------------------------------------------------------------------ */

/* \p{L}: ASCII + Latin-1 + Latin Extended A/B (+ IPA/modifier region), Greek & Coptic, Greek
 * Extended, Latin Extended Additional (Vietnamese diacritics), Cyrillic, curated Arabic letter
 * bands, CJK Unified Ideographs + Extension A + compatibility ideographs, Hiragana/Katakana,
 * Hangul Jamo / compat-Jamo / syllables — the scripts fdit targets. Decimal bounds keep this
 * table readable and allocation-free. */
static bool is_letter_cp(uint32_t cp) {
    return (cp >= 65u && cp <= 90u) || (cp >= 97u && cp <= 122u) ||
           cp == 170u || cp == 181u || cp == 186u ||
           (cp >= 192u && cp <= 214u) || (cp >= 216u && cp <= 246u) || (cp >= 248u && cp <= 255u) ||
           (cp >= 256u && cp <= 687u) ||        /* Latin Ext-A/B + IPA/modifiers */
           (cp >= 880u && cp <= 1023u) ||       /* Greek & Coptic */
           (cp >= 1024u && cp <= 1279u) ||      /* Cyrillic */
           (cp >= 7680u && cp <= 7935u) ||      /* Latin Ext-Additional (Vietnamese) */
           (cp >= 7936u && cp <= 8191u) ||      /* Greek Extended */
           (cp >= 1568u && cp <= 1610u) ||      /* Arabic letters (main band) */
           (cp >= 64336u && cp <= 65023u) ||    /* Arabic presentation forms */
           (cp >= 13312u && cp <= 19903u) ||    /* CJK Extension A */
           (cp >= 19968u && cp <= 40959u) ||    /* CJK Unified Ideographs */
           (cp >= 63744u && cp <= 64255u) ||    /* CJK Compatibility Ideographs */
           (cp >= 12353u && cp <= 12438u) ||    /* Hiragana */
           (cp >= 12449u && cp <= 12540u) ||    /* Katakana (+ prolonged sound mark) */
           (cp >= 4352u && cp <= 4607u) ||      /* Hangul Jamo */
           (cp >= 43360u && cp <= 43391u) ||    /* Hangul Compat Jamos */
           (cp >= 44032u && cp <= 55267u);      /* Hangul Syllables */
}

/* \p{N} (Nd subset): ASCII digits + common Unicode decimal-digit bands. */
static bool is_digit_cp(uint32_t cp) {
    return (cp >= 48u && cp <= 57u) ||      /* ASCII 0-9                 */
           (cp >= 1632u && cp <= 1641u) ||  /* Arabic-Indic U+0660..U+0669 (Nd) */
           (cp >= 1776u && cp <= 1785u) ||  /* Extended Arabic-Indic U+06F0..U+06F9 */
           (cp >= 2406u && cp <= 2415u) ||  /* Devanagari                */
           (cp >= 2534u && cp <= 2543u) ||  /* Bengali                   */
           (cp >= 65296u && cp <= 65305u);  /* Fullwidth                 */
}

/* \s: exactly the Unicode White_Space set Python re uses — NOTE: ASCII FS..US (0x1C..0x1F) are
 * NOT whitespace for Python/HF regex and must stay excluded here. */
static bool is_space_cp(uint32_t cp) {
    return (cp >= 9u && cp <= 13u) ||       /* TAB LF VT FF CR           */
           cp == 32u ||                     /* SPACE                     */
           cp == 133u ||                    /* NEL                       */
           cp == 160u ||                    /* NBSP                      */
           cp == 5760u ||                   /* Ogham space mark          */
           (cp >= 8192u && cp <= 8202u) ||  /* various spaces            */
           (cp >= 8232u && cp <= 8233u) ||  /* LINE / PARAGRAPH sep      */
           cp == 8239u ||                   /* NNBSP                     */
           cp == 8287u ||                   /* MEDIUM SPACE              */
           cp == 12288u;                    /* IDEOGRAPHIC SPACE         */
}

/* ------------------------------------------------------------------ */
/* GPT-2 bytes_to_unicode bijection                                    */
/* ------------------------------------------------------------------ */

static void build_bytes_to_unicode(uint32_t out[256]) {
    bool in_cs[256];
    for (int b = 0; b < 256; ++b) in_cs[b] = false;
    for (int b = 33; b <= 126; ++b) in_cs[b] = true;    /* '!' .. '~'  */
    for (int b = 161; b <= 172; ++b) in_cs[b] = true;   /* '¡' .. '¬'  */
    for (int b = 174; b <= 255; ++b) in_cs[b] = true;   /* '®' .. 'ÿ'  */
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        out[b] = in_cs[b] ? static_cast<uint32_t>(b) : next++;
    }
}

/* ------------------------------------------------------------------ */
/* Bounded file reading                                                */
/* ------------------------------------------------------------------ */

/* Reads path into *out with a hard size cap. allow_missing=true treats a plain open failure as
 * "empty file" (used for the optional tokenizer_config.json). Returns FDIT_Q21_TOK_OK or ERR_IO. */
static int32_t read_file_bounded(const char* path, std::string* out, bool allow_missing) {
    out->clear();
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return allow_missing ? FDIT_Q21_TOK_OK : FDIT_Q21_TOK_ERR_IO;
    char buf[65536];
    size_t total = 0;
    for (;;) {
        const size_t got = std::fread(buf, 1, sizeof(buf), f);
        if (got > 0) {
            total += got;
            if (total > kMaxFileBytes) { std::fclose(f); return FDIT_Q21_TOK_ERR_IO; }
            out->append(buf, got);
        }
        if (got < sizeof(buf)) break; /* short read => EOF for regular files */
    }
    const bool errored = std::ferror(f) != 0;
    std::fclose(f);
    return errored ? FDIT_Q21_TOK_ERR_IO : FDIT_Q21_TOK_OK;
}

static void strip_utf8_bom(std::string* s) {
    if (s->size() >= 3 && static_cast<unsigned char>((*s)[0]) == 0xEFu &&
        static_cast<unsigned char>((*s)[1]) == 0xBBu && static_cast<unsigned char>((*s)[2]) == 0xBFu) {
        s->erase(0, 3);
    }
}

/* ------------------------------------------------------------------ */
/* Strict zero-dependency JSON parsing                                 */
/* ------------------------------------------------------------------ */

static void json_skip_ws(const std::string& s, size_t* pos) {
    while (*pos < s.size()) {
        const char c = s[*pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++(*pos);
        else break;
    }
}

static bool json_hex4(const std::string& s, size_t* pos, uint32_t* out) {
    if (*pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        const char c = s[*pos + static_cast<size_t>(i)];
        uint32_t d;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    *pos += 4;
    *out = v;
    return true;
}

/* Parses a JSON string starting at *pos (which must point at the opening quote); appends the
 * decoded UTF-8 to *out and advances *pos past the closing quote. Handles \" \\ \/ \b \f \n \r \t
 * and \uXXXX including UTF-16 surrogate pairs. Rejects raw control chars and lone surrogates. */
static bool json_parse_string(const std::string& s, size_t* pos, std::string* out) {
    if (*pos >= s.size() || s[*pos] != '"') return false;
    ++(*pos);
    while (true) {
        if (*pos >= s.size()) return false;
        const char c = s[*pos];
        if (c == '"') { ++(*pos); return true; }
        if (static_cast<unsigned char>(c) < 0x20u) return false; /* raw control char */
        if (c != '\\') { out->push_back(c); ++(*pos); continue; }
        ++(*pos);
        if (*pos >= s.size()) return false;
        const char e = s[*pos];
        ++(*pos);
        switch (e) {
            case '"':  out->push_back('"');  break;
            case '\\': out->push_back('\\'); break;
            case '/':  out->push_back('/');  break;
            case 'b':  out->push_back('\b'); break;
            case 'f':  out->push_back('\f'); break;
            case 'n':  out->push_back('\n'); break;
            case 'r':  out->push_back('\r'); break;
            case 't':  out->push_back('\t'); break;
            case 'u': {
                uint32_t hi = 0;
                if (!json_hex4(s, pos, &hi)) return false;
                uint32_t cp = hi;
                if (hi >= 55296u && hi <= 56319u) {          /* high surrogate: need a low one */
                    if (*pos + 6 > s.size() || s[*pos] != '\\' || s[*pos + 1] != 'u') return false;
                    *pos += 2;
                    uint32_t lo = 0;
                    if (!json_hex4(s, pos, &lo)) return false;
                    if (lo < 56320u || lo > 57343u) return false; /* lone/invalid low surrogate */
                    cp = 65536u + ((hi - 55296u) << 10) + (lo - 56320u);
                } else if (hi >= 56320u && hi <= 57343u) {
                    return false;                               /* lone low surrogate */
                }
                utf8_append_cp(out, cp);
                break;
            }
            default: return false;                              /* unknown escape => strict error */
        }
    }
}

/* Flat vocab.json parser: a single object mapping token strings to non-negative integer ids. */
static bool json_parse_vocab(const std::string& s, std::unordered_map<std::string, int32_t>* vocab) {
    size_t p = 0;
    json_skip_ws(s, &p);
    if (p >= s.size() || s[p] != '{') return false;
    ++p;
    json_skip_ws(s, &p);
    if (p < s.size() && s[p] == '}') { ++p; json_skip_ws(s, &p); return p == s.size(); }
    while (true) {
        json_skip_ws(s, &p);
        std::string key;
        if (!json_parse_string(s, &p, &key)) return false;
        json_skip_ws(s, &p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        json_skip_ws(s, &p);
        if (p >= s.size() || s[p] == '-' || !(s[p] >= '0' && s[p] <= '9')) return false; /* ids >= 0 */
        uint64_t val = 0;
        int digits = 0;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
            val = val * 10u + static_cast<uint64_t>(s[p] - '0');
            if (val > 2147483647u) return false;
            ++p; ++digits;
        }
        if (digits == 0) return false;
        const bool inserted = vocab->emplace(std::move(key), static_cast<int32_t>(val)).second;
        if (!inserted) return false;                            /* duplicate key => strict error */
        json_skip_ws(s, &p);
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == '}') { ++p; break; }
        return false;
    }
    json_skip_ws(s, &p);
    return p == s.size();                                       /* trailing garbage => error */
}

/* Minimal recursive JSON DOM — only what tokenizer_config.json needs (added_tokens_decoder). */
struct JVal {
    enum T { kNull, kBool, kNum, kStr, kArr, kObj };
    T t = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const std::string& key) const {
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

static bool json_parse_value(const std::string& s, size_t* pos, int depth, JVal* out);

static bool json_parse_array(const std::string& s, size_t* pos, int depth, JVal* out) {
    ++(*pos); /* '[' */
    out->t = JVal::kArr;
    json_skip_ws(s, pos);
    if (*pos < s.size() && s[*pos] == ']') { ++(*pos); return true; }
    while (true) {
        JVal item;
        if (!json_parse_value(s, pos, depth + 1, &item)) return false;
        out->arr.push_back(std::move(item));
        json_skip_ws(s, pos);
        if (*pos < s.size() && s[*pos] == ',') { ++(*pos); json_skip_ws(s, pos); continue; }
        if (*pos < s.size() && s[*pos] == ']') { ++(*pos); return true; }
        return false;
    }
}

static bool json_parse_object(const std::string& s, size_t* pos, int depth, JVal* out) {
    ++(*pos); /* '{' */
    out->t = JVal::kObj;
    json_skip_ws(s, pos);
    if (*pos < s.size() && s[*pos] == '}') { ++(*pos); return true; }
    while (true) {
        json_skip_ws(s, pos);
        std::string key;
        if (!json_parse_string(s, pos, &key)) return false;
        json_skip_ws(s, pos);
        if (*pos >= s.size() || s[*pos] != ':') return false;
        ++(*pos);
        JVal val;
        if (!json_parse_value(s, pos, depth + 1, &val)) return false;
        out->obj.emplace_back(std::move(key), std::move(val));
        json_skip_ws(s, pos);
        if (*pos < s.size() && s[*pos] == ',') { ++(*pos); continue; }
        if (*pos < s.size() && s[*pos] == '}') { ++(*pos); return true; }
        return false;
    }
}

static bool json_parse_value(const std::string& s, size_t* pos, int depth, JVal* out) {
    if (depth > 64 || *pos >= s.size()) return false;           /* bounded recursion */
    json_skip_ws(s, pos);
    const char c = s[*pos];
    if (c == '"') { out->t = JVal::kStr; return json_parse_string(s, pos, &out->str); }
    if (c == '{') return json_parse_object(s, pos, depth, out);
    if (c == '[') return json_parse_array(s, pos, depth, out);
    if (s.compare(*pos, 4, "true") == 0)  { *pos += 4; out->t = JVal::kBool; out->b = true;  return true; }
    if (s.compare(*pos, 5, "false") == 0) { *pos += 5; out->t = JVal::kBool; out->b = false; return true; }
    if (s.compare(*pos, 4, "null") == 0)  { *pos += 4; out->t = JVal::kNull; return true; }
    /* number: scan the token then strtod */
    size_t q = *pos;
    while (q < s.size()) {
        const char d = s[q];
        if ((d >= '0' && d <= '9') || d == '-' || d == '+' || d == '.' || d == 'e' || d == 'E') ++q;
        else break;
    }
    if (q == *pos) return false;
    const std::string tok = s.substr(*pos, q - *pos);
    char* endp = nullptr;
    const double v = std::strtod(tok.c_str(), &endp);
    if (endp == nullptr || *endp != '\0') return false;
    *pos = q;
    out->t = JVal::kNum;
    out->num = v;
    return true;
}

/* ------------------------------------------------------------------ */
/* merges.txt parser                                                   */
/* ------------------------------------------------------------------ */

/* ONLY the leading "#version:" header line is skipped — every other line, INCLUDING lines whose
 * first token starts with '#' (e.g. "## ##", "#include ...": ~96 real merges in Qwen's merges.txt),
 * is a genuine merge pair "tokenA tokenB" (byte-level unicode-mapped tokens never contain a
 * literal space or newline), stored verbatim as the rank-map key. First occurrence wins. */
static int32_t parse_merges(const std::string& s, std::unordered_map<std::string, uint32_t>* ranks) {
    size_t pos = 0;
    uint32_t rank = 0;
    bool first_line = true;
    while (pos < s.size()) {
        size_t e = s.find('\n', pos);
        size_t line_end = (e == std::string::npos) ? s.size() : e;
        size_t le = line_end;
        if (le > pos && s[le - 1] == '\r') --le;                  /* tolerate CRLF */
        const bool is_version_header = first_line && le >= pos + 9 &&
                                       std::memcmp(s.data() + pos, "#version:", 9) == 0;
        if (!is_version_header) {                                 /* keep ALL '#*' merge lines! */
            const size_t sp = s.find(' ', pos);
            if (sp == std::string::npos || sp >= le) return FDIT_Q21_TOK_ERR_FORMAT; /* need "a b" */
            ranks->emplace(s.substr(pos, le - pos), rank);        /* whole trimmed line is the key */
            ++rank;
        }
        first_line = false;
        if (e == std::string::npos) break;
        pos = e + 1;
    }
    return FDIT_Q21_TOK_OK;
}

/* ------------------------------------------------------------------ */
/* Special / added tokens                                              */
/* ------------------------------------------------------------------ */

/* Fallback list mirroring tokenizer_config.json's added_tokens_decoder when the config file is
 * absent. HF splits on ALL added tokens regardless of the "special" flag. */
static const struct { const char* content; int32_t id; } kFallbackSpecials[] = {
    {"<|endoftext|>",       FDIT_Q21_TOK_ENDOFTEXT},
    {"<|im_start|>",        FDIT_Q21_TOK_IM_START},
    {"<|im_end|>",          FDIT_Q21_TOK_IM_END},
    {"<|object_ref_start|>", 151646},
    {"<|object_ref_end|>",   151647},
    {"<|box_start|>",       151648},
    {"<|box_end|>",         151649},
    {"<|quad_start|>",      151650},
    {"<|quad_end|>",        151651},
    {"<|vision_start|>",    FDIT_Q21_TOK_VISION_START},
    {"<|vision_end|>",      FDIT_Q21_TOK_VISION_END},
    {"<|vision_pad|>",      151654},
    {"<|image_pad|>",       FDIT_Q21_TOK_IMAGE_PAD},
    {"<|video_pad|>",       151656},
    {"<tool_call>",         151657},
    {"</tool_call>",        151658},
    {"<|fim_prefix|>",      151659},
    {"<|fim_middle|>",      151660},
    {"<|fim_suffix|>",      151661},
    {"<|fim_pad|>",         151662},
    {"<|repo_name|>",       151663},
    {"<|file_sep|>",        151664},
    {"<tool_response>",     151665},
    {"</tool_response>",    151666},
    {"<think>",             151667},
    {"</think>",            151668},
};

static void build_specials(const JVal* cfg, std::vector<std::pair<std::string, int32_t>>* out) {
    std::unordered_map<std::string, int32_t> m;
    for (const auto& fs : kFallbackSpecials) m.emplace(fs.content, fs.id);
    if (cfg != nullptr) {
        const JVal* atd = cfg->find("added_tokens_decoder");
        if (atd != nullptr && atd->t == JVal::kObj) {
            for (const auto& kv : atd->obj) {
                const JVal* entry = &kv.second;
                if (entry->t != JVal::kObj) continue;
                const JVal* content = entry->find("content");
                if (content == nullptr || content->t != JVal::kStr || content->str.empty()) continue; /* never store "" */
                char* endp = nullptr;
                const long id = std::strtol(kv.first.c_str(), &endp, 10);
                if (endp == nullptr || *endp != '\0' || id < 0 || id > 2147483647L) continue;
                m[content->str] = static_cast<int32_t>(id);      /* config overrides fallback */
            }
        }
    }
    /* Guarantee the canonical constants are always recognized. */
    struct Req { const char* content; int32_t id; };
    static const Req kReq[] = {
        {"<|endoftext|>", FDIT_Q21_TOK_ENDOFTEXT}, {"<|im_start|>", FDIT_Q21_TOK_IM_START},
        {"<|im_end|>", FDIT_Q21_TOK_IM_END},       {"<|vision_start|>", FDIT_Q21_TOK_VISION_START},
        {"<|vision_end|>", FDIT_Q21_TOK_VISION_END}, {"<|image_pad|>", FDIT_Q21_TOK_IMAGE_PAD},
    };
    for (const auto& r : kReq) m.emplace(r.content, r.id);

    out->clear();
    out->reserve(m.size());
    for (const auto& kv : m) out->emplace_back(kv.first, kv.second);
    /* Longest-first so scanning is greedy-longest (no special token is a prefix of another here,
     * but keep it robust); ties broken lexicographically for determinism. */
    std::sort(out->begin(), out->end(), [](const std::pair<std::string, int32_t>& a,
                                           const std::pair<std::string, int32_t>& b) {
        if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
        return a.first < b.first;
    });
}

/* ------------------------------------------------------------------ */
/* Pre-tokenizer: the exact Qwen2/Cl100k regex, hand-rolled            */
/*   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|     */
/*   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+                */
/* Alternatives are tried in order and the first success wins; unmatched */
/* characters are dropped (Split/Isolated semantics), mirroring finditer. */
/* ------------------------------------------------------------------ */

/* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) — ASCII apostrophe contractions, case-insensitive. */
static size_t alt_contraction(const char* s, size_t n, size_t i) {
    if (i >= n || s[i] != '\'') return 0;
    static const char* kSufs[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* suf : kSufs) {
        size_t k = std::strlen(suf);
        bool ok = true;
        for (size_t t = 0; t < k; ++t) {
            if (i + 1 + t >= n) { ok = false; break; }
            char c = s[i + 1 + t];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            if (c != suf[t]) { ok = false; break; }
        }
        if (ok) return 1 + k;
    }
    return 0;
}

static size_t measure_letter_run(const char* s, size_t n, size_t i) {
    size_t total = 0;
    while (i + total < n) {
        uint32_t cp = 0;
        const size_t cl = utf8_decode_at(s, n, i + total, &cp);
        if (!is_letter_cp(cp)) break;
        total += cl;
    }
    return total;
}

/* Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+ — optional single prefix char (greedy, with backtracking to
 * "no prefix" when no letter follows), then one or more letters. */
static size_t alt_letter_or_prefix(const char* s, size_t n, size_t i) {
    uint32_t cp = 0;
    const size_t cl = utf8_decode_at(s, n, i, &cp);
    const bool prefix_ok = !is_letter_cp(cp) && !is_digit_cp(cp) && cp != '\r' && cp != '\n';
    if (prefix_ok) {
        const size_t lr = measure_letter_run(s, n, i + cl);
        if (lr > 0) return cl + lr;                              /* prefix + letters          */
    }
    const size_t lr0 = measure_letter_run(s, n, i);              /* backtrack: bare letters+   */
    return lr0 > 0 ? lr0 : 0;
}

/* Alt 3: \p{N} — a single digit code point. */
static size_t alt_digit(const char* s, size_t n, size_t i) {
    uint32_t cp = 0;
    const size_t cl = utf8_decode_at(s, n, i, &cp);
    return is_digit_cp(cp) ? cl : 0;
}

static size_t measure_punct_run(const char* s, size_t n, size_t start) {
    size_t pos = start;
    while (pos < n) {
        uint32_t cp = 0;
        const size_t cl = utf8_decode_at(s, n, pos, &cp);
        if (is_space_cp(cp) || is_letter_cp(cp) || is_digit_cp(cp)) break;
        pos += cl;                                               /* [^\s\p{L}\p{N}] greedy */
    }
    if (pos == start) return 0;                                  /* need at least one      */
    while (pos < n && (s[pos] == '\r' || s[pos] == '\n')) ++pos; /* [\r\n]* greedy          */
    return pos - start;
}

/* Alt 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*` — optional literal space (backtracks if the run is empty),
 * then a run of non-space/non-letter/non-digit chars, then any trailing CR/LF run. */
static size_t alt_punct_run(const char* s, size_t n, size_t i) {
    uint32_t c0 = 0;
    const size_t l0 = utf8_decode_at(s, n, i, &c0);
    if (c0 == ' ') {                                             /* greedy ` ?` first */
        const size_t m = measure_punct_run(s, n, i + l0);
        if (m > 0) return l0 + m;
    }
    return measure_punct_run(s, n, i);                           /* backtrack: no space */
}

static size_t measure_ws_run(const char* s, size_t n, size_t i) {
    size_t total = 0;
    while (i + total < n) {
        uint32_t cp = 0;
        const size_t cl = utf8_decode_at(s, n, i + total, &cp);
        if (!is_space_cp(cp)) break;
        total += cl;
    }
    return total;
}

/* Alt 5: `\s*[\r\n]+` — longest span ending in CR/LF inside the maximal whitespace run: scan
 * backwards for the highest byte that is CR or LF (equivalent to greedy \s* with backtracking). */
static size_t alt_nl_run(const char* s, size_t n, size_t i) {
    const size_t j = i + measure_ws_run(s, n, i);
    if (j == i) return 0;                                        /* no whitespace at all  */
    for (size_t p = j; p-- > i;) {                               /* p from j-1 down to i */
        if (s[p] == '\r' || s[p] == '\n') return p + 1 - i;      /* \s*=[i,p) [\r\n]+ rest */
    }
    return 0;                                                    /* run holds no CR/LF   */
}

/* Alt 6: `\s+(?!\S)` — greedy \s+ with backtracking over WHOLE UTF-8 codepoints: full run when it
 * ends at EOS, else back up by the exact byte length of the LAST whitespace codepoint (NEVER a raw
 * nr-1 byte cut, which would split multibyte ws like U+00A0/U+3000 mid-codepoint), failing when the
 * run holds only one codepoint. */
static size_t alt_trailing_ws(const char* s, size_t n, size_t i) {
    size_t total = 0;
    size_t last_ws_start = 0;                 /* byte offset of the last ws codepoint in the run */
    bool any = false;
    while (i + total < n) {
        uint32_t cp = 0;
        const size_t cl = utf8_decode_at(s, n, i + total, &cp);
        if (!is_space_cp(cp)) break;
        last_ws_start = total;
        total += cl;
        any = true;
    }
    if (!any) return 0;
    if (i + total == n) return total;                                  /* EOS after run: lookahead ok */
    return last_ws_start > 0 ? last_ws_start : 0;                      /* single-cp run => fail       */
}

/* Alt 7: `\s+` — plain maximal whitespace run. */
/* Splits s[lo..hi) into pre-token spans (absolute byte offsets), mirroring regex finditer with
 * the seven alternatives tried in order. Unmatched characters are dropped (no span emitted). */
static void pretokenize(const char* s, size_t lo, size_t hi, std::vector<std::pair<size_t, size_t>>* spans) {
    spans->clear();
    size_t i = lo;
    while (i < hi) {
        size_t m = alt_contraction(s, hi, i);
        if (!m) m = alt_letter_or_prefix(s, hi, i);
        if (!m) m = alt_digit(s, hi, i);
        if (!m) m = alt_punct_run(s, hi, i);
        if (!m) m = alt_nl_run(s, hi, i);
        if (!m) m = alt_trailing_ws(s, hi, i);
        if (!m) m = measure_ws_run(s, hi, i);                    /* Alt 7: \s+ (non-ws => 0 => drop) */
        if (!m) {                                                /* unmatched: drop char   */
            uint32_t cp = 0;
            const size_t cl = utf8_decode_at(s, hi, i, &cp);
            i += cl;
            continue;                                            /* no span emitted         */
        }
        spans->emplace_back(i, m);
        i += m;
    }
}

/* ------------------------------------------------------------------ */
/* BPE core                                                            */
/* ------------------------------------------------------------------ */

/* Byte-level-BPE encodes one special-free segment s[start..start+len): pre-tokenize into words,
 * map each word's bytes through bytes_to_unicode, greedily merge min-rank pairs (all occurrences
 * per pass, left-to-right — the HF/tokenizers GPT-2 loop), then look every final symbol up in the
 * vocab. Returns FDIT_Q21_TOK_OK or ERR_FORMAT if a symbol is missing from the vocab. */
static int32_t encode_segment(const FditQwen21Tokenizer* tok, const char* s, size_t start, size_t len,
                              std::vector<int32_t>* ids) {
    std::vector<std::pair<size_t, size_t>> spans;
    pretokenize(s, start, start + len, &spans);

    std::vector<std::string> syms;   /* current symbol list of the word being merged          */
    std::vector<std::string> nxt;    /* scratch for the merged word                           */
    std::string key;                 /* scratch pair key "a b"                                */
    key.reserve(64);

    for (const auto& sp : spans) {
        const size_t w_start = sp.first;
        const size_t w_len = sp.second;

        syms.clear();
        syms.reserve(w_len);
        for (size_t t = 0; t < w_len; ++t) {                     /* bytes -> unicode symbols   */
            const auto b = static_cast<unsigned char>(s[w_start + t]);
            char buf[4];
            const size_t bl = utf8_encode_cp(buf, tok->b2u[b]);
            syms.emplace_back(buf, bl);
        }

        while (syms.size() > 1) {                                /* min-rank greedy merge loop */
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_i = static_cast<size_t>(-1);
            for (size_t t = 0; t + 1 < syms.size(); ++t) {
                key.clear();
                key += syms[t];
                key += ' ';
                key += syms[t + 1];
                const auto it = tok->ranks.find(key);
                if (it != tok->ranks.end() && it->second < best_rank) {
                    best_rank = it->second;                      /* strict < keeps leftmost    */
                    best_i = t;
                }
            }
            if (best_i == static_cast<size_t>(-1)) break;        /* no ranked pair left        */

            const std::string a = syms[best_i];                  /* merge ALL occurrences of   */
            const std::string b = syms[best_i + 1];              /* the winning pair per pass  */
            nxt.clear();
            for (size_t t = 0; t < syms.size();) {
                if (t + 1 < syms.size() && syms[t] == a && syms[t + 1] == b) {
                    std::string merged = a;
                    merged += b;
                    nxt.push_back(std::move(merged));
                    t += 2;                                      /* non-overlapping            */
                } else {
                    nxt.push_back(syms[t]);
                    ++t;
                }
            }
            syms.swap(nxt);
        }

        for (const std::string& sym : syms) {
            const auto it = tok->vocab.find(sym);
            if (it == tok->vocab.end()) return FDIT_Q21_TOK_ERR_FORMAT; /* byte-level vocab covers all */
            ids->push_back(it->second);
        }
    }
    return FDIT_Q21_TOK_OK;
}

/* Encodes full UTF-8 text: splits out added/special tokens literally (longest-first byte scan —
 * their contents are pure ASCII so UTF-8 continuation bytes can never fake a match), BPE-encodes
 * every segment between them, and appends everything to *ids in order. */
static int32_t encode_full(const FditQwen21Tokenizer* tok, const char* text, size_t len,
                           std::vector<int32_t>* ids) {
    size_t seg_start = 0;
    size_t i = 0;
    while (i < len) {
        const std::pair<std::string, int32_t>* hit = nullptr;
        for (const auto& sp : tok->specials) {                   /* longest-first             */
            if (sp.first.empty()) continue;                      /* defensive: never zero-length match */
            if (len - i >= sp.first.size() && std::memcmp(text + i, sp.first.data(), sp.first.size()) == 0) {
                hit = &sp;
                break;
            }
        }
        if (hit != nullptr) {
            const int32_t rc = encode_segment(tok, text, seg_start, i - seg_start, ids);
            if (rc != FDIT_Q21_TOK_OK) return rc;
            ids->push_back(hit->second);                         /* literal special token     */
            i += hit->first.size();
            seg_start = i;
        } else {
            ++i;
        }
    }
    return encode_segment(tok, text, seg_start, len - seg_start, ids);
}

/* Shared output contract for both encode entry points: length query when out_ids == NULL, else
 * copy-or-overflow with the required length always reported through *out_len. */
static int32_t finish_encode(const std::vector<int32_t>& ids, int32_t* out_ids, int32_t max_out_ids,
                             int32_t* out_len) {
    if (ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return FDIT_Q21_TOK_ERR_OVERFLOW;                        /* unreachable in practice   */
    }
    *out_len = static_cast<int32_t>(ids.size());                 /* exact required length     */
    if (out_ids == nullptr) return FDIT_Q21_TOK_OK;              /* length-query mode         */
    if (static_cast<int64_t>(ids.size()) > static_cast<int64_t>(max_out_ids)) {
        return FDIT_Q21_TOK_ERR_OVERFLOW;                        /* caller may retry bigger   */
    }
    if (!ids.empty()) {                                          /* sizeof hygiene: bytes!    */
        std::memcpy(out_ids, ids.data(), ids.size() * sizeof(int32_t));
    }
    return FDIT_Q21_TOK_OK;
}

/* ------------------------------------------------------------------ */
/* W4 vision grid (mirrors fdit_qwen3vl_te.cu exactly)                 */
/* ------------------------------------------------------------------ */

/* Resize-to-32-multiple dims with floor 32 (round-half-up), merged grid = resized/32 after the
 * 2x2 spatial merge — identical arithmetic to W4's qv grid computation for every valid (w,h). */
static void grid_core(int32_t w, int32_t h, int32_t* out_merged_h, int32_t* out_merged_w) {
    const int32_t wb = std::max(32, ((w + 16) / 32) * 32);       /* W4: max(32,((w+16)/32)*32) */
    const int32_t hb = std::max(32, ((h + 16) / 32) * 32);       /* W4: max(32,((h+16)/32)*32) */
    *out_merged_h = hb / 32;                                     /* post spatial_merge rows    */
    *out_merged_w = wb / 32;                                     /* post spatial_merge cols    */
}

/* ------------------------------------------------------------------ */
/* Load implementation                                                 */
/* ------------------------------------------------------------------ */

static int32_t load_impl(FditQwen21Tokenizer* tok, const char* dir) {
    std::string d(dir);
    while (!d.empty() && (d.back() == '/' || d.back() == '\\')) d.pop_back(); /* both separators */
    if (d.empty()) return FDIT_Q21_TOK_ERR_ARG;

    std::string vocab_s, merges_s, cfg_s;
    int32_t rc = read_file_bounded((d + "/vocab.json").c_str(), &vocab_s, false);   /* '/' works on Win too */
    if (rc != FDIT_Q21_TOK_OK) return rc;                                             /* missing => ERR_IO   */
    rc = read_file_bounded((d + "/merges.txt").c_str(), &merges_s, false);
    if (rc != FDIT_Q21_TOK_OK) return rc;
    rc = read_file_bounded((d + "/tokenizer_config.json").c_str(), &cfg_s, true);    /* optional          */
    if (rc != FDIT_Q21_TOK_OK) return rc;

    strip_utf8_bom(&vocab_s);
    strip_utf8_bom(&merges_s);
    strip_utf8_bom(&cfg_s);

    if (!json_parse_vocab(vocab_s, &tok->vocab)) return FDIT_Q21_TOK_ERR_FORMAT;
    if (tok->vocab.empty()) return FDIT_Q21_TOK_ERR_FORMAT;      /* degenerate vocab          */
    rc = parse_merges(merges_s, &tok->ranks);
    if (rc != FDIT_Q21_TOK_OK) return rc;

    JVal cfg;                                                    /* optional config DOM       */
    const bool have_cfg = !cfg_s.empty();
    if (have_cfg) {
        size_t p = 0;
        json_skip_ws(cfg_s, &p);
        if (!json_parse_value(cfg_s, &p, 0, &cfg)) return FDIT_Q21_TOK_ERR_FORMAT;
        json_skip_ws(cfg_s, &p);
        if (p != cfg_s.size()) return FDIT_Q21_TOK_ERR_FORMAT;   /* trailing garbage          */
    }
    build_specials(have_cfg ? &cfg : nullptr, &tok->specials);

    build_bytes_to_unicode(tok->b2u);
    tok->vocab.reserve(tok->vocab.size() + 1024);                /* mild rehash avoidance     */
    return FDIT_Q21_TOK_OK;
}

} // namespace

/* ==================================================================== */
/* Public C API — EXACTLY these five symbols are exported.               */
/* ==================================================================== */

FDIT_API int32_t fdit_qwen21_tokenizer_load(const char* tokenizer_dir, FditQwen21Tokenizer** out_tok) {
    if (tokenizer_dir == nullptr || out_tok == nullptr) return FDIT_Q21_TOK_ERR_ARG;
    *out_tok = nullptr;
    std::unique_ptr<FditQwen21Tokenizer> tok(new (std::nothrow) FditQwen21Tokenizer);
    if (!tok) return FDIT_Q21_TOK_ERR_OOM;
    const int32_t rc = load_impl(tok.get(), tokenizer_dir);
    if (rc != FDIT_Q21_TOK_OK) return rc;                        /* unique_ptr frees => no leak */
    *out_tok = tok.release();
    return FDIT_Q21_TOK_OK;
}

FDIT_API void fdit_qwen21_tokenizer_free(FditQwen21Tokenizer* tok) {
    delete tok;                                                  /* NULL-safe by construction  */
}

FDIT_API int32_t fdit_qwen21_tokenizer_encode_raw(const FditQwen21Tokenizer* tok, const char* utf8_text,
                                                  int32_t* out_ids, int32_t max_out_ids, int32_t* out_len) {
    if (tok == nullptr || utf8_text == nullptr || out_len == nullptr) return FDIT_Q21_TOK_ERR_ARG;
    if (max_out_ids < 0) return FDIT_Q21_TOK_ERR_ARG;              /* negative capacity is an arg error */
    std::vector<int32_t> ids;
    ids.reserve(64);
    const int32_t rc = encode_full(tok, utf8_text, std::strlen(utf8_text), &ids);
    if (rc != FDIT_Q21_TOK_OK) return rc;
    return finish_encode(ids, out_ids, max_out_ids, out_len);
}

FDIT_API int32_t fdit_qwen21_tokenizer_encode_qwen21_prompt(const FditQwen21Tokenizer* tok,
                                                            const char* user_prompt_utf8,
                                                            const int32_t* ref_widths_opt,
                                                            const int32_t* ref_heights_opt, int32_t num_refs,
                                                            int32_t* out_ids, int32_t max_out_ids, int32_t* out_len) {
    if (tok == nullptr || user_prompt_utf8 == nullptr || out_len == nullptr) return FDIT_Q21_TOK_ERR_ARG;
    if (max_out_ids < 0) return FDIT_Q21_TOK_ERR_ARG;              /* negative capacity is an arg error */
    if (num_refs < 0 || num_refs > 16) return FDIT_Q21_TOK_ERR_ARG;
    if (num_refs > 0 && (ref_widths_opt == nullptr || ref_heights_opt == nullptr)) return FDIT_Q21_TOK_ERR_ARG;

    /* Exact Qwen-Image-2.1 template from comfy/text_encoders/qwen_image21.py. */
    static const char kSystemPrompt[] =
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
    static const char kUserOpen[] = "<|im_start|>user\n";
    static const char kTail[] = "<|im_end|>\n<|im_start|>assistant\n";
    static const char kVisionStart[] = "<|vision_start|>";
    static const char kVisionEnd[] = "<|vision_end|>";
    static const char kImagePad[] = "<|image_pad|>";              /* repeated gh*gw times       */

    std::string full;
    full.reserve(512 + std::strlen(user_prompt_utf8) + static_cast<size_t>(num_refs) * 64u);
    full += kSystemPrompt;
    full += kUserOpen;
    for (int32_t i = 0; i < num_refs; ++i) {                      /* " ".join(ref blocks)      */
        const int32_t w = ref_widths_opt[i];
        const int32_t h = ref_heights_opt[i];
        if (w <= 0 || h <= 0 || w > 8192 || h > 8192) return FDIT_Q21_TOK_ERR_ARG; /* W4 bounds */
        if (i > 0) full += ' ';                                   /* single space separator     */
        full += "<image";                                         /* <image{i+1}> textual tag   */
        full += std::to_string(i + 1);
        full += '>';
        full += kVisionStart;                                     /* <|vision_start|>           */
        int32_t gh = 0, gw = 0;
        grid_core(w, h, &gh, &gw);                                /* exact W4 merged grid       */
        const size_t pads = static_cast<size_t>(gh) * static_cast<size_t>(gw);
        for (size_t p = 0; p < pads; ++p) full += kImagePad;      /* <|image_pad|> x gh*gw      */
        full += kVisionEnd;                                       /* <|vision_end|>             */
    }
    full += user_prompt_utf8;                                     /* refs prefix the prompt     */
    full += kTail;

    std::vector<int32_t> ids;
    ids.reserve(64);
    const int32_t rc = encode_full(tok, full.c_str(), full.size(), &ids);
    if (rc != FDIT_Q21_TOK_OK) return rc;
    return finish_encode(ids, out_ids, max_out_ids, out_len);
}

FDIT_API int32_t fdit_qwen21_tokenizer_compute_vision_grid(int32_t img_w, int32_t img_h,
                                                           int32_t* out_merged_h, int32_t* out_merged_w) {
    if (out_merged_h == nullptr || out_merged_w == nullptr) return FDIT_Q21_TOK_ERR_ARG;
    if (img_w <= 0 || img_h <= 0 || img_w > 8192 || img_h > 8192) return FDIT_Q21_TOK_ERR_ARG;
    grid_core(img_w, img_h, out_merged_h, out_merged_w);
    return FDIT_Q21_TOK_OK;
}
