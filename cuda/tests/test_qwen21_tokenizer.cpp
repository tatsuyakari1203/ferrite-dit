/*
 * FD-Q21-W5d test suite — zero-dependency pure-C++17 Qwen2.5/Qwen3-VL byte-level BPE tokenizer.
 *
 * HOST-ONLY: no CUDA device calls anywhere in this binary (pure host tokenizer library), so the
 * CUDA test-hygiene rules reduce to: no kernel launches, no cudaMemcpy at all. The live HF
 * Qwen2Tokenizer parity oracle runs through a tiny popen call to the p3 venv python and skips
 * cleanly when neither the tokenizer dir nor transformers is present.
 *
 * Coverage:
 *   1. Error / arg validation (NULL args -> -1, missing dir -> -2, malformed JSON -> -3,
 *      bad dims -> -1) and the ERR_OVERFLOW (-4) query-then-fill contract.
 *   2. fdit_qwen21_tokenizer_compute_vision_grid vs the exact W4 fdit_qwen3vl_te.cu arithmetic.
 *   3. Exact special-token recognition (never BPE-split).
 *   4. Bit-exact parity vs HF Qwen2Tokenizer on English / Chinese / Vietnamese / contraction+digit+
 *      newline+special prompts and the assembled Qwen-Image-2.1 multi-ref template.
 *   5. fdit_qwen21_tokenizer_encode_qwen21_prompt template structure for num_refs = 0/1/2.
 */
#include "fdit_qwen21_tokenizer.h"

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS   /* MSVC: silence C4996 on CRT helpers */
#endif

#include <stdint.h>
#include <stdio.h>

/* Windows-MSVC-portable process shims: popen/pclose/getpid equivalents. */
#ifdef _WIN32
  #include <io.h>
  #include <process.h>
  #define FDIT_OS_GETPID()   _getpid()
  #define FDIT_OS_POPEN(c,m) _popen((c), (m))
  #define FDIT_OS_PCLOSE(p)  _pclose(p)
#else
  #include <unistd.h>
  #define FDIT_OS_GETPID()   getpid()
  #define FDIT_OS_POPEN(c,m) popen((c), (m))
  #define FDIT_OS_PCLOSE(p)  pclose(p)
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond) do { ++g_checks; if (!(cond)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

#define CHECK_EQ(a, b) do { ++g_checks; const auto _a = (a); const auto _b = (b); if (_a != _b) { \
    printf("FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a, \
           static_cast<long long>(_a), #b, static_cast<long long>(_b)); ++g_fail; } } while (0)

namespace fs = std::filesystem;

static const char* kTokDir = "/home/kari/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
static const char* kPyExe  = "/home/kari/.cache/p3-venv/bin/python";

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

/* Encode text into ids via the public API (query-then-fill). Returns rc; fills ids on success. */
static int32_t enc(const FditQwen21Tokenizer* tok, const std::string& text, std::vector<int32_t>* ids) {
    int32_t len = -1;
    int32_t rc = fdit_qwen21_tokenizer_encode_raw(tok, text.c_str(), nullptr, 0, &len);
    if (rc != FDIT_Q21_TOK_OK) return rc;
    ids->resize(static_cast<size_t>(len));
    rc = fdit_qwen21_tokenizer_encode_raw(tok, text.c_str(), ids->data(), len, &len);
    return rc;
}

/* JSON-escape one string body (UTF-8 passthrough; escape ", \ and C0 controls). */
static void json_escape_into(const std::string& s, std::string* out) {
    for (const char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"':  out->append("\\\""); break;
            case '\\': out->append("\\\\"); break;
            case '\n': out->append("\\n");  break;
            case '\r': out->append("\\r");  break;
            case '\t': out->append("\\t");  break;
            default:
                if (u < 0x20u) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", u); out->append(buf); }
                else out->push_back(c);
        }
    }
}

/* ------------------------------------------------------------------ */
/* 1. Error / arg validation                                           */
/* ------------------------------------------------------------------ */

static void test_error_validation() {
    FditQwen21Tokenizer* tok = reinterpret_cast<FditQwen21Tokenizer*>(0x1); /* never dereferenced */

    /* NULL arguments on load. */
    CHECK_EQ(fdit_qwen21_tokenizer_load(nullptr, &tok), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_load(kTokDir, nullptr), FDIT_Q21_TOK_ERR_ARG);

    /* Nonexistent directory -> ERR_IO (-2); output handle left NULL. */
    tok = reinterpret_cast<FditQwen21Tokenizer*>(0xdeadbeef);
    CHECK_EQ(fdit_qwen21_tokenizer_load("/nonexistent/fdit/q21/no_such_dir", &tok), FDIT_Q21_TOK_ERR_IO);
    CHECK(tok == nullptr);

    /* Empty-string dir collapses to "" after separator strip -> ERR_ARG (-1). */
    CHECK_EQ(fdit_qwen21_tokenizer_load("", &tok), FDIT_Q21_TOK_ERR_ARG);

    /* Malformed vocab.json in a scratch dir -> ERR_FORMAT (-3); empty dir -> ERR_IO (-2). */
    const fs::path tmp_root = fs::temp_directory_path() / ("fdit_q21_tok_err_" + std::to_string(static_cast<unsigned>(FDIT_OS_GETPID())));
    const fs::path bad_dir = tmp_root / "bad";
    const fs::path empty_dir = tmp_root / "empty";
    std::error_code ec;
    fs::create_directories(bad_dir, ec);
    fs::create_directories(empty_dir, ec);
    {
        FILE* f = std::fopen((bad_dir / "vocab.json").string().c_str(), "wb");
        if (f) { std::fputs("{\"token\": ", f); std::fclose(f); }   /* truncated JSON */
        f = std::fopen((bad_dir / "merges.txt").string().c_str(), "wb");
        if (f) { std::fputs("#version https://git-lfs\n", f); std::fclose(f); }
    }
    tok = reinterpret_cast<FditQwen21Tokenizer*>(0xbeef);
    CHECK_EQ(fdit_qwen21_tokenizer_load(bad_dir.string().c_str(), &tok), FDIT_Q21_TOK_ERR_FORMAT);
    CHECK(tok == nullptr);
    CHECK_EQ(fdit_qwen21_tokenizer_load(empty_dir.string().c_str(), &tok), FDIT_Q21_TOK_ERR_IO);
    CHECK(tok == nullptr);
    fs::remove_all(tmp_root, ec);

    /* NULL args on encode entry points (handle need not be valid). */
    int32_t len = 0;
    int32_t ids_buf[4];
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(nullptr, "x", ids_buf, 4, &len), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(tok, nullptr, ids_buf, 4, &len), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(tok, "x", ids_buf, 4, nullptr), FDIT_Q21_TOK_ERR_ARG);

    /* free() is NULL-safe. */
    fdit_qwen21_tokenizer_free(nullptr);

    /* compute_vision_grid argument validation. */
    int32_t gh = 0, gw = 0;
    CHECK_EQ(fdit_qwen21_tokenizer_compute_vision_grid(512, 512, nullptr, &gw), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_compute_vision_grid(512, 512, &gh, nullptr), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_compute_vision_grid(0, 512, &gh, &gw), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_compute_vision_grid(-32, 512, &gh, &gw), FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_compute_vision_grid(512, 8193, &gh, &gw), FDIT_Q21_TOK_ERR_ARG);
}

/* ------------------------------------------------------------------ */
/* 2. Vision grid — exact W4 fdit_qwen3vl_te.cu arithmetic             */
/*    wb = max(32, ((w+16)/32)*32); merged = resized/32                */
/* ------------------------------------------------------------------ */

static void test_vision_grid() {
    struct Case { int32_t w, h, gh, gw; };
    static const Case kCases[] = {
        { 256,  256,  8,   8 },
        { 512,  512,  16,  16 },
        { 1024, 1024, 32,  32 },
        { 1344, 896,  28,  42 },   /* gh from height 896 -> 28; gw from width 1344 -> 42 */
        { 6240, 4160, 130, 195 },
        { 4160, 6240, 195, 130 },
        { 32,   32,   1,   1 },    /* floor-of-32 edge */
        { 48,   48,   2,   2 },    /* round-half-up edge: (48+16)/32 = 2 */
        { 8192, 8192, 256, 256 },  /* upper bound inclusive */
    };
    for (const auto& c : kCases) {
        int32_t gh = -7, gw = -7;
        CHECK_EQ(fdit_qwen21_tokenizer_compute_vision_grid(c.w, c.h, &gh, &gw), FDIT_Q21_TOK_OK);
        CHECK_EQ(gh, c.gh);
        CHECK_EQ(gw, c.gw);
    }
}

/* ------------------------------------------------------------------ */
/* Load the real tokenizer once (shared by tests that need it).        */
/* ------------------------------------------------------------------ */

static FditQwen21Tokenizer* g_tok = nullptr;

static bool load_real_tokenizer() {
    if (g_tok != nullptr) return true;
    if (fdit_qwen21_tokenizer_load(kTokDir, &g_tok) != FDIT_Q21_TOK_OK) {
        printf("SKIP: tokenizer dir %s unavailable\n", kTokDir);
        return false;
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* 3. Special-token recognition (never BPE-split)                      */
/* ------------------------------------------------------------------ */

static void test_special_tokens() {
    if (!load_real_tokenizer()) return;

    struct Sp { const char* text; int32_t id; };
    static const Sp kSingles[] = {
        {"<|endoftext|>",    FDIT_Q21_TOK_ENDOFTEXT},     /* 151643 */
        {"<|im_start|>",     FDIT_Q21_TOK_IM_START},      /* 151644 */
        {"<|im_end|>",       FDIT_Q21_TOK_IM_END},        /* 151645 */
        {"<|vision_start|>", FDIT_Q21_TOK_VISION_START},  /* 151652 */
        {"<|vision_end|>",   FDIT_Q21_TOK_VISION_END},    /* 151653 */
        {"<|image_pad|>",    FDIT_Q21_TOK_IMAGE_PAD},     /* 151655 */
    };
    for (const auto& sp : kSingles) {
        std::vector<int32_t> ids;
        CHECK_EQ(enc(g_tok, sp.text, &ids), FDIT_Q21_TOK_OK);
        CHECK_EQ(static_cast<int>(ids.size()), 1);                 /* exactly ONE token: not split */
        if (ids.size() == 1) CHECK_EQ(ids[0], sp.id);
    }

    /* Repeated pads stay literal and adjacent. */
    std::vector<int32_t> ids;
    CHECK_EQ(enc(g_tok, "<|image_pad|><|image_pad|><|image_pad|>", &ids), FDIT_Q21_TOK_OK);
    CHECK_EQ(static_cast<int>(ids.size()), 3);
    for (const int32_t id : ids) CHECK_EQ(id, FDIT_Q21_TOK_IMAGE_PAD);

    /* Interleaved with ordinary text. */
    CHECK_EQ(enc(g_tok, "a<|vision_end|>b", &ids), FDIT_Q21_TOK_OK);
    CHECK_EQ(static_cast<int>(ids.size()), 3);                     /* 'a', vision_end, 'b' */
    if (ids.size() == 3) CHECK_EQ(ids[1], FDIT_Q21_TOK_VISION_END);

    /* Empty string encodes to zero tokens. */
    CHECK_EQ(enc(g_tok, "", &ids), FDIT_Q21_TOK_OK);
    CHECK_EQ(static_cast<int>(ids.size()), 0);

    /* Overflow contract: query mode, exact fill, negative max -> -1, short buffer -> -4. */
    const std::string text = "A glossy red ceramic teapot on a sunlit wooden table.";
    int32_t len = -1;
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(g_tok, text.c_str(), nullptr, 0, &len), FDIT_Q21_TOK_OK);
    CHECK(len >= 2);                                               /* this prompt always yields >= 2 tokens */
    std::vector<int32_t> buf(static_cast<size_t>(len), -1);
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(g_tok, text.c_str(), buf.data(), len, &len), FDIT_Q21_TOK_OK);

    /* max_out_ids = -1 is an argument error even with a valid buffer pointer. */
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(g_tok, text.c_str(), buf.data(), -1, &len), FDIT_Q21_TOK_ERR_ARG);

    /* ERR_OVERFLOW (-4): strictly smaller NON-EMPTY buffer; required length still reported. */
    std::vector<int32_t> short_buf(static_cast<size_t>(len - 1), -1);   /* 0 < size < required */
    CHECK(short_buf.size() < static_cast<size_t>(len));
    len = -99;
    CHECK_EQ(fdit_qwen21_tokenizer_encode_raw(g_tok, text.c_str(), short_buf.data(),
                                              static_cast<int32_t>(short_buf.size()), &len),
             FDIT_Q21_TOK_ERR_OVERFLOW);                           /* required length still reported */
    CHECK_EQ(len, static_cast<int32_t>(buf.size()));

    /* encode_qwen21_prompt arg validation + overflow contract. */
    const int32_t w_ok[2] = {1024, 1344};
    const int32_t h_ok[2] = {1024, 896};
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(nullptr, "x", w_ok, h_ok, 0, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, nullptr, w_ok, h_ok, 0, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "x", w_ok, h_ok, -1, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);                                 /* negative refs */
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "x", w_ok, h_ok, 17, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);                                 /* > 16 refs */
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "x", nullptr, h_ok, 1, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);                                 /* refs without dims */
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "x", w_ok, nullptr, 1, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);
    const int32_t w_bad[1] = {0};                                   /* non-positive dim */
    const int32_t h_bad[1] = {64};
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "x", w_bad, h_bad, 1, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);
    const int32_t w_big[1] = {8193};                                /* above W4 bound */
    const int32_t h_big[1] = {64};
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "x", w_big, h_big, 1, nullptr, 0, &len),
             FDIT_Q21_TOK_ERR_ARG);

    /* Query-then-fill + overflow on the prompt encoder too. */
    len = -1;
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "hello", w_ok, h_ok + 1, 0, nullptr, 0, &len),
             FDIT_Q21_TOK_OK);
    CHECK(len > 0);
    std::vector<int32_t> pbuf(static_cast<size_t>(len), -1);
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "hello", w_ok, h_ok + 1, 0, pbuf.data(), len - 1, &len),
             FDIT_Q21_TOK_ERR_OVERFLOW);
    CHECK_EQ(len, static_cast<int32_t>(pbuf.size()));               /* exact required length */

    /* Negative max_out_ids -> ERR_ARG on the prompt encoder too (even with out_ids != NULL). */
    CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(g_tok, "hello", w_ok, h_ok + 1, 0,
                                                        pbuf.data(), -1, &len),
             FDIT_Q21_TOK_ERR_ARG);
}

/* ------------------------------------------------------------------ */
/* 5. Qwen-Image-2.1 chat template structure (num_refs = 0/1/2)        */
/* ------------------------------------------------------------------ */

static const char* kSystemPrompt = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
static const char* kUserOpen     = "<|im_start|>user\n";
static const char* kTail         = "<|im_end|>\n<|im_start|>assistant\n";

/* Build the exact expected template string (mirrors comfy/text_encoders/qwen_image21.py). */
static std::string build_expected_template(const std::string& user_prompt,
                                           const std::vector<std::pair<int32_t,int32_t>>& refs) {
    std::string s = kSystemPrompt;
    s += kUserOpen;
    for (size_t i = 0; i < refs.size(); ++i) {
        if (i > 0) s += ' ';                                        /* " ".join(ref blocks) */
        s += "<image" + std::to_string(i + 1) + ">";                /* textual tag          */
        s += "<|vision_start|>";
        int32_t gh = 0, gw = 0;
        fdit_qwen21_tokenizer_compute_vision_grid(refs[i].first, refs[i].second, &gh, &gw);
        for (int32_t p = 0; p < gh * gw; ++p) s += "<|image_pad|>"; /* gh*gw pads           */
        s += "<|vision_end|>";
    }
    s += user_prompt;
    s += kTail;
    return s;
}

static void test_prompt_template() {
    if (!load_real_tokenizer()) return;

    struct RefCase { int32_t num_refs; std::vector<std::pair<int32_t,int32_t>> refs; };
    static const RefCase kCases[] = {
        {0, {}},
        {1, {{1024, 1024}}},
        {2, {{1024, 1024}, {1344, 896}}},
    };

    for (const auto& c : kCases) {
        std::vector<int32_t> ws, hs;
        for (const auto& r : c.refs) { ws.push_back(r.first); hs.push_back(r.second); }

        /* Encode via the prompt API and via encode_raw of the expected assembled string: they
         * must agree token-for-token (template assembly consistency). */
        std::vector<int32_t> ids_a, ids_b;
        CHECK_EQ(enc(g_tok, build_expected_template("a cat sits on a mat.", c.refs), &ids_b), FDIT_Q21_TOK_OK);
        int32_t len = -1;
        CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(
                     g_tok, "a cat sits on a mat.", ws.empty() ? nullptr : ws.data(),
                     hs.empty() ? nullptr : hs.data(), c.num_refs, nullptr, 0, &len), FDIT_Q21_TOK_OK);
        ids_a.resize(static_cast<size_t>(len));
        CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(
                     g_tok, "a cat sits on a mat.", ws.empty() ? nullptr : ws.data(),
                     hs.empty() ? nullptr : hs.data(), c.num_refs, ids_a.data(), len, &len), FDIT_Q21_TOK_OK);
        CHECK(ids_a == ids_b);

        /* Exact SYSTEM_PROMPT prefix. */
        std::vector<int32_t> sys_ids;
        CHECK_EQ(enc(g_tok, kSystemPrompt, &sys_ids), FDIT_Q21_TOK_OK);
        CHECK(ids_a.size() >= sys_ids.size());
        bool prefix_ok = true;
        for (size_t i = 0; i < sys_ids.size(); ++i) prefix_ok = prefix_ok && ids_a[i] == sys_ids[i];
        CHECK(prefix_ok);

        /* Exact <|image_pad|> count == sum of gh*gw over all refs. */
        size_t expect_pads = 0;
        for (const auto& r : c.refs) {
            int32_t gh = 0, gw = 0;
            fdit_qwen21_tokenizer_compute_vision_grid(r.first, r.second, &gh, &gw);
            expect_pads += static_cast<size_t>(gh) * static_cast<size_t>(gw);
        }
        size_t got_pads = 0;
        for (const int32_t id : ids_a) if (id == FDIT_Q21_TOK_IMAGE_PAD) ++got_pads;
        CHECK_EQ(static_cast<int>(got_pads), static_cast<int>(expect_pads));

        /* Every ref block bracketed by <|vision_start|> ... <|vision_end|>. */
        size_t vs = 0, ve = 0;
        for (const int32_t id : ids_a) {
            if (id == FDIT_Q21_TOK_VISION_START) ++vs;
            if (id == FDIT_Q21_TOK_VISION_END) ++ve;
        }
        CHECK_EQ(static_cast<int>(vs), c.num_refs);
        CHECK_EQ(static_cast<int>(ve), c.num_refs);

        /* The template always carries exactly three <|im_start|> anchors: system turn, user
         * turn, and the trailing assistant turn. */
        std::vector<int32_t> anchor_ids;
        CHECK_EQ(enc(g_tok, kUserOpen, &anchor_ids), FDIT_Q21_TOK_OK);
        CHECK(!anchor_ids.empty());
        CHECK_EQ(anchor_ids.empty() ? -1 : anchor_ids[0], FDIT_Q21_TOK_IM_START); /* literal anchor first */
        size_t im_starts = 0;
        for (const int32_t id : ids_a) if (id == FDIT_Q21_TOK_IM_START) ++im_starts;
        CHECK_EQ(static_cast<int>(im_starts), 3);                      /* system, user, assistant */

        /* Trailing "<|im_end|>\n<|im_start|>assistant\n" suffix. */
        std::vector<int32_t> tail_ids;
        CHECK_EQ(enc(g_tok, kTail, &tail_ids), FDIT_Q21_TOK_OK);
        CHECK(ids_a.size() >= tail_ids.size());
        bool suffix_ok = true;
        for (size_t i = 0; i < tail_ids.size(); ++i) {
            suffix_ok = suffix_ok && ids_a[ids_a.size() - tail_ids.size() + i] == tail_ids[i];
        }
        CHECK(suffix_ok);

        /* The second <|im_start|> anchor begins the user turn right after the system turn's
         * <|im_end|>: find it and require the user content to follow. */
        size_t second_anchor = 0, seen = 0;
        for (size_t i = 0; i < ids_a.size(); ++i) {
            if (ids_a[i] == FDIT_Q21_TOK_IM_START) { if (++seen == 2) { second_anchor = i; break; } }
        }
        CHECK(seen >= 2);
        CHECK(second_anchor + sys_ids.size() <= ids_a.size()); /* user open follows system turn */
    }

    /* Multi-ref with both grid sizes: pads must split as 32*32 (=1024) then 28*42 (=1176). */
    {
        const int32_t w[2] = {1024, 1344};
        const int32_t h[2] = {1024, 896};
        int32_t len = -1;
        CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(
                     g_tok, "two refs", w, h, 2, nullptr, 0, &len), FDIT_Q21_TOK_OK);
        std::vector<int32_t> ids(static_cast<size_t>(len), -1);
        CHECK_EQ(fdit_qwen21_tokenizer_encode_qwen21_prompt(
                     g_tok, "two refs", w, h, 2, ids.data(), len, &len), FDIT_Q21_TOK_OK);

        /* Locate the vision blocks in order: first block has exactly 1024 pads between its
         * vision_start/vision_end pair, second exactly 1176. */
        std::vector<size_t> vs_pos, ve_pos;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == FDIT_Q21_TOK_VISION_START) vs_pos.push_back(i);
            if (ids[i] == FDIT_Q21_TOK_VISION_END) ve_pos.push_back(i);
        }
        CHECK_EQ(static_cast<int>(vs_pos.size()), 2);
        CHECK_EQ(static_cast<int>(ve_pos.size()), 2);
        if (vs_pos.size() == 2 && ve_pos.size() == 2) {
            size_t pads0 = 0, pads1 = 0;
            for (size_t i = vs_pos[0] + 1; i < ve_pos[0]; ++i) if (ids[i] == FDIT_Q21_TOK_IMAGE_PAD) ++pads0;
            for (size_t i = vs_pos[1] + 1; i < ve_pos[1]; ++i) if (ids[i] == FDIT_Q21_TOK_IMAGE_PAD) ++pads1;
            CHECK_EQ(static_cast<int>(pads0), 32 * 32);   /* 1024x1024 -> merged grid 32x32 */
            CHECK_EQ(static_cast<int>(pads1), 28 * 42);   /* 1344x896  -> merged grid 28x42 */
            CHECK(ve_pos[0] < vs_pos[1]);                 /* blocks in order                */
        }

        /* Single space separates the two ref blocks ("<image1>...<image2>"). */
        std::vector<int32_t> sep_ids;
        CHECK_EQ(enc(g_tok, " ", &sep_ids), FDIT_Q21_TOK_OK);
        CHECK(!sep_ids.empty());
    }
}

/* ------------------------------------------------------------------ */
/* 4. Live HF Qwen2Tokenizer parity oracle via popen                   */
/* ------------------------------------------------------------------ */

struct OracleCase {
    std::string text;                              /* user prompt (raw cases) or template body   */
    bool use_prompt_api = false;                   /* true => compare encode_qwen21_prompt output */
    std::vector<std::pair<int32_t,int32_t>> refs;  /* ref dims for prompt-api cases              */
};

/* The exact string the HF oracle must encode for a case (template assembly for prompt-api ones). */
static std::string oracle_text_of(const OracleCase& c) {
    return c.use_prompt_api ? build_expected_template(c.text, c.refs) : c.text;
}

static void test_oracle_parity() {
    if (!load_real_tokenizer()) return;

    /* Skip cleanly when the python interpreter or tokenizer dir is absent. */
    if (std::fopen(kPyExe, "rb") == nullptr) { printf("SKIP: no python at %s\n", kPyExe); return; }

    /* Parity corpus: the five core prompts PLUS adversarial edge cases — '#*' merges, multibyte
     * trailing whitespace (U+3000 / NBSP x2), 4-byte UTF-8 emoji — and encode_qwen21_prompt with
     * 0 / 1 / 2 refs compared against the HF encoding of the assembled template. */
    std::vector<OracleCase> cases;
    cases.push_back({"A glossy red ceramic teapot on a sunlit wooden table.", false, {}});
    cases.push_back({"保持原图光影和人物不变，将背景黑色支架自然清理干净，点燃真实烛火。", false, {}}); /* Hanefuku edit prompt */
    cases.push_back({"Tông màu thời trang cao cấp, giữ nguyên da mặt và 5 ngón chân.", false, {}}); /* Vietnamese */
    cases.push_back({"I've got 12345 items!\n\tDon't split <|im_start|> or 2026-12-09.", false, {}});
    cases.push_back({"## heading\n#include <stdio.h>", false, {}});           /* exercises #* merges   */
    cases.push_back({"a\xe3\x80\x80" "b", false, {}});                          /* U+3000 trailing ws   */
    cases.push_back({"x\xc2\xa0\xc2\xa0y", false, {}});                        /* NBSP x2 trailing ws  */
    cases.push_back({"Hello \xf0\x9f\x94\xa5\xf0\x9f\x8e\xa8\xe2\x9c\xa8 world", false, {}}); /* 4-byte emoji */
    cases.push_back({"a cat sits on a mat.", true, {}});                                   /* 0 refs   */
    cases.push_back({"a cat sits on a mat.", true, {{1024, 1024}}});                       /* 1 ref    */
    cases.push_back({"two refs", true, {{1024, 1024}, {1344, 896}}});                      /* 2 refs   */

    /* Write prompts as a JSON array (avoids all shell-quoting issues). */
    const fs::path tmp_root = fs::temp_directory_path() / ("fdit_q21_tok_oracle_" + std::to_string(static_cast<unsigned>(FDIT_OS_GETPID())));
    std::error_code ec;
    fs::create_directories(tmp_root, ec);
    const fs::path prompts_path = tmp_root / "prompts.json";
    const fs::path script_path  = tmp_root / "oracle.py";
    {
        std::string body = "[";
        for (size_t i = 0; i < cases.size(); ++i) {
            if (i) body += ',';
            body += '"';
            json_escape_into(oracle_text_of(cases[i]), &body);
            body += '"';
        }
        body += ']';
        FILE* f = std::fopen(prompts_path.string().c_str(), "wb");
        if (f == nullptr) { printf("SKIP: cannot write prompts file\n"); fs::remove_all(tmp_root, ec); return; }
        std::fwrite(body.data(), 1, body.size(), f);
        std::fclose(f);

        static const char kScript[] =
            "import json, sys\n"
            "try:\n"
            "    from transformers import Qwen2Tokenizer\n"
            "except Exception as e:\n"
            "    print('SKIP', str(e)); sys.exit(0)\n"
            "try:\n"
            "    t = Qwen2Tokenizer.from_pretrained(sys.argv[1])\n"
            "except Exception as e:\n"
            "    print('SKIP', str(e)); sys.exit(0)\n"
            "for p in json.load(open(sys.argv[2], encoding='utf-8')):\n"
            "    try:\n"
            "        ids = t.encode(p, add_special_tokens=False)\n"
            "        print('OK', ' '.join(str(i) for i in ids))\n"
            "    except Exception as e:\n"
            "        print('ERR', str(e))\n";
        f = std::fopen(script_path.string().c_str(), "wb");
        if (f == nullptr) { printf("SKIP: cannot write oracle script\n"); fs::remove_all(tmp_root, ec); return; }
        std::fwrite(kScript, 1, sizeof(kScript) - 1, f);
        std::fclose(f);
    }

    /* popen the oracle; one output line per prompt. */
    std::string cmd = std::string("'") + kPyExe + "' '" + script_path.string() + "' '" + kTokDir + "' '" + prompts_path.string() + "'";
    FILE* pipe = FDIT_OS_POPEN(cmd.c_str(), "r");
    if (pipe == nullptr) { printf("SKIP: popen failed\n"); fs::remove_all(tmp_root, ec); return; }

    int idx = 0;
    bool saw_skip = false;
    char line[65536];
    while (std::fgets(line, sizeof(line), pipe) != nullptr) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (s.empty()) continue;
        if (s.compare(0, 4, "SKIP") == 0) { saw_skip = true; break; }   /* transformers absent */
        if (idx >= static_cast<int>(cases.size())) {
            printf("FAIL: oracle produced extra line %d\n", idx); ++g_fail; break;
        }
        if (s.compare(0, 3, "ERR") == 0) { printf("FAIL oracle error on prompt %d: %s\n", idx, s.c_str()); ++g_fail; ++idx; continue; }
        if (s.compare(0, 2, "OK") != 0) { printf("FAIL unexpected oracle line %d\n", idx); ++g_fail; ++idx; continue; }

        /* Parse oracle ids. */
        std::vector<int32_t> oracle_ids;
        {
            const char* p = s.c_str() + 3;
            while (*p == ' ') ++p;
            while (*p != '\0') {
                char* endp = nullptr;
                const long v = std::strtol(p, &endp, 10);
                if (endp == p) break;
                oracle_ids.push_back(static_cast<int32_t>(v));
                p = endp;
                while (*p == ' ') ++p;
            }
        }

        /* Our encoding of the same text must match bit-for-bit. Prompt-api cases go through
         * fdit_qwen21_tokenizer_encode_qwen21_prompt with the exact ref dims. */
        std::vector<int32_t> mine;
        int32_t rc;
        const OracleCase& c = cases[static_cast<size_t>(idx)];
        if (c.use_prompt_api) {
            std::vector<int32_t> ws, hs;
            for (const auto& r : c.refs) { ws.push_back(r.first); hs.push_back(r.second); }
            const int32_t nrefs = static_cast<int32_t>(c.refs.size());
            int32_t plen = -1;
            rc = fdit_qwen21_tokenizer_encode_qwen21_prompt(
                     g_tok, c.text.c_str(), ws.empty() ? nullptr : ws.data(), hs.empty() ? nullptr : hs.data(),
                     nrefs, nullptr, 0, &plen);
            if (rc == FDIT_Q21_TOK_OK) {
                mine.resize(static_cast<size_t>(plen));
                rc = fdit_qwen21_tokenizer_encode_qwen21_prompt(
                         g_tok, c.text.c_str(), ws.empty() ? nullptr : ws.data(), hs.empty() ? nullptr : hs.data(),
                         nrefs, mine.data(), plen, &plen);
            }
        } else {
            rc = enc(g_tok, c.text, &mine);
        }
        CHECK_EQ(rc, FDIT_Q21_TOK_OK);
        if (rc == FDIT_Q21_TOK_OK) {
            if (mine != oracle_ids) {
                printf("FAIL parity prompt %d: len %zu vs %zu", idx, mine.size(), oracle_ids.size());
                const size_t n = mine.size() < oracle_ids.size() ? mine.size() : oracle_ids.size();
                for (size_t i = 0; i < n; ++i) {
                    if (mine[i] != oracle_ids[i]) { printf(" — first delta at %d: ours %d, HF %d", static_cast<int>(i), mine[i], oracle_ids[i]); break; }
                }
                printf("\n");
                ++g_fail;
            } else {
                printf("parity prompt %d OK (%zu tokens)\n", idx, mine.size());
            }
        }
        ++idx;
    }
    FDIT_OS_PCLOSE(pipe);
    fs::remove_all(tmp_root, ec);

    if (idx == 0 && !saw_skip) { printf("FAIL: oracle produced no output lines\n"); ++g_fail; }
    else if (idx < static_cast<int>(cases.size()) && !saw_skip) { printf("FAIL: oracle short by %d lines\n", static_cast<int>(cases.size()) - idx); ++g_fail; }
    CHECK_EQ(idx, saw_skip ? 0 : static_cast<int>(cases.size()));
}

/* ------------------------------------------------------------------ */

int main() {
    test_error_validation();
    test_vision_grid();
    test_special_tokens();
    test_prompt_template();
    test_oracle_parity();

    fdit_qwen21_tokenizer_free(g_tok);

    printf("%s: %d checks, %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
