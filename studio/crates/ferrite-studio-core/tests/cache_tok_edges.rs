//! Standalone edge-case integration tests for `ferrite_studio_core::prompt_cache` and
//! `ferrite_studio_core::tokenizer`.
//!
//! Zero GPU, zero `libferrite_dit.so` runtime load, fully deterministic, < 2 s wall time.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;

use ferrite_studio_core::prompt_cache::{
    CachedEmbedding, DEFAULT_PROMPT_CACHE_BYTES, DEFAULT_PROMPT_CACHE_MAX_ENTRIES, PromptCacheKey,
    PromptEmbeddingCache, normalize_prompt,
};
use ferrite_studio_core::tokenizer::{
    DEFAULT_KLEIN_SEQ_LEN, PromptTemplate, QWEN3_PAD_TOKEN_ID, TokenizerBridge, TokenizerError,
    TokenizerMode, format_prompt, pad_or_truncate,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn embedding(bytes: usize) -> CachedEmbedding {
    CachedEmbedding::new(vec![7u8; bytes], 1, 1, 1)
}

fn key(id: &str, layers: Vec<i32>, prompt: &str, seq_len: u32) -> PromptCacheKey {
    PromptCacheKey::new(id, layers, prompt, seq_len)
}

/// Deterministic xorshift64* PRNG (no external deps) used by the fuzz test.
fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Exact mirror of `PromptEmbeddingCache`'s accounting rules, used to cross-check the real
/// cache's `entries` / `used_bytes` / `evictions` after every fuzz operation.
struct LruMirror {
    order: VecDeque<(PromptCacheKey, usize)>, // front = least recently used
    used: usize,
    max_bytes: usize,
    max_entries: usize,
    evictions: u64,
}

impl LruMirror {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            order: VecDeque::new(),
            used: 0,
            max_bytes,
            max_entries,
            evictions: 0,
        }
    }

    fn insert(&mut self, k: PromptCacheKey, bytes: usize) {
        if let Some(pos) = self.order.iter().position(|(ek, _)| ek == &k) {
            self.used -= self.order[pos].1;
            self.order.remove(pos);
        }
        while (self.used + bytes > self.max_bytes || self.order.len() >= self.max_entries)
            && !self.order.is_empty()
        {
            let (_, b) = self.order.pop_front().expect("non-empty");
            self.used -= b;
            self.evictions += 1;
        }
        self.used += bytes;
        self.order.push_back((k, bytes));
    }

    fn bump(&mut self, k: &PromptCacheKey) {
        if let Some(pos) = self.order.iter().position(|(ek, _)| ek == k) {
            let entry = self.order.remove(pos).expect("found");
            self.order.push_back(entry);
        }
    }

    fn clear(&mut self) {
        self.order.clear();
        self.used = 0;
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    fn used_bytes(&self) -> usize {
        self.used
    }

    fn evictions(&self) -> u64 {
        self.evictions
    }
}

// ---------------------------------------------------------------------------
// prompt_cache: normalization & keys
// ---------------------------------------------------------------------------

#[test]
fn normalize_prompt_crlf_trim_and_verbatim_interior() {
    assert_eq!(normalize_prompt("  a\r\nb  "), "a\nb");
    assert_eq!(normalize_prompt("\r\n\t hello \r\n"), "hello");
    // Interior punctuation, casing, and Unicode are preserved verbatim.
    assert_eq!(
        normalize_prompt("Tiếng Việt — 你好 🎨"),
        "Tiếng Việt — 你好 🎨"
    );
    assert_eq!(normalize_prompt(""), "");
}

#[test]
fn cache_key_normalization_equality_and_distinctness() {
    let base = key("te", vec![1, 2], "  a\r\nb  ", 7);
    let same = key("te", vec![1, 2], "a\nb", 7);
    assert_eq!(base, same, "normalized prompts must produce equal keys");

    let other_seq = key("te", vec![1, 2], "a\nb", 8);
    assert_ne!(base, other_seq, "seq_len is part of the key");

    let other_layers = key("te", vec![1], "a\nb", 7);
    assert_ne!(base, other_layers, "extract_layers are part of the key");

    let other_model = key("te-2", vec![1, 2], "a\nb", 7);
    assert_ne!(base, other_model, "te_model_id is part of the key");

    let other_prompt = key("te", vec![1, 2], "a\nb!", 7);
    assert_ne!(base, other_prompt, "prompt text is part of the key");
}

// ---------------------------------------------------------------------------
// prompt_cache: hit/miss, LRU eviction, byte-budget invariants
// ---------------------------------------------------------------------------

#[test]
fn default_cache_defaults() {
    let cache = PromptEmbeddingCache::default();
    let s = cache.stats();
    assert_eq!(s.max_bytes, DEFAULT_PROMPT_CACHE_BYTES);
    assert_eq!(DEFAULT_PROMPT_CACHE_BYTES, 256 * 1024 * 1024);
    assert_eq!(DEFAULT_PROMPT_CACHE_MAX_ENTRIES, 512);
    assert_eq!(s.entries, 0);
    assert_eq!(s.used_bytes, 0);
    assert_eq!(
        (s.hits, s.misses, s.evictions, s.oversized_skips),
        (0, 0, 0, 0)
    );
}

#[test]
fn hit_miss_accounting() {
    let mut cache = PromptEmbeddingCache::new(1024);
    let k = key("te", vec![0], "hello", 4);

    assert!(cache.get(&k).is_none(), "cold miss");
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().hits, 0);

    assert!(cache.insert(k.clone(), embedding(64)));
    let got = cache.get(&k).expect("hit after insert");
    assert_eq!(got.byte_len(), 64);
    let s = cache.stats();
    assert_eq!((s.hits, s.misses), (1, 1));
    assert_eq!(s.entries, 1);
    assert_eq!(s.used_bytes, 64);

    // Repeated hits keep counting and keep used_bytes conserved.
    assert!(cache.get(&k).is_some());
    assert_eq!(cache.stats().hits, 2);
    assert_eq!(cache.stats().used_bytes, 64);

    // A miss on a distinct key does not disturb resident bytes.
    let missing = key("te", vec![0], "world", 4);
    assert!(cache.get(&missing).is_none());
    let s = cache.stats();
    assert_eq!((s.hits, s.misses), (2, 2));
    assert_eq!(s.used_bytes, 64);
}

#[test]
fn lru_eviction_under_tight_byte_cap() {
    // Cap of exactly 100 bytes; entries of 40 bytes each.
    let mut cache = PromptEmbeddingCache::new(100);
    let a = key("te", vec![0], "a", 1);
    let b = key("te", vec![0], "b", 1);
    let c = key("te", vec![0], "c", 1);

    assert!(cache.insert(a.clone(), embedding(40)));
    assert!(cache.insert(b.clone(), embedding(40)));
    assert_eq!(cache.stats().used_bytes, 80);

    // Touch `a` so `b` becomes the least-recently-used entry.
    assert!(cache.get(&a).is_some());

    // Inserting `c` (40 bytes) exceeds the cap -> exactly one eviction (`b`).
    assert!(cache.insert(c.clone(), embedding(40)));
    let s = cache.stats();
    assert_eq!(s.entries, 2);
    assert_eq!(s.used_bytes, 80);
    assert!(s.used_bytes <= s.max_bytes);
    assert_eq!(s.evictions, 1);
    assert!(cache.get(&a).is_some(), "recently used `a` survives");
    assert!(cache.get(&b).is_none(), "LRU victim `b` was evicted");
    assert!(cache.get(&c).is_some(), "freshly inserted `c` survives");
}

#[test]
fn byte_budget_boundary_and_oversized_safety() {
    let mut cache = PromptEmbeddingCache::new(100);
    let k1 = key("te", vec![0], "one", 1);
    let k2 = key("te", vec![0], "two", 1);

    // Exact-fit boundary: used_bytes == max_bytes is allowed (evict only on `>`).
    assert!(cache.insert(k1.clone(), embedding(60)));
    assert!(cache.insert(k2.clone(), embedding(40)));
    let s = cache.stats();
    assert_eq!(s.used_bytes, 100);
    assert_eq!(s.entries, 2);
    assert_eq!(s.evictions, 0);

    // One more byte forces an eviction and preserves `used_bytes <= max_bytes`.
    let k3 = key("te", vec![0], "three", 1);
    assert!(cache.insert(k3.clone(), embedding(1)));
    let s = cache.stats();
    assert!(s.used_bytes <= s.max_bytes);
    assert!(s.entries <= 2);
    assert_eq!(s.evictions, 1);

    // Oversized entries are cleanly rejected without poisoning the cache.
    let big = key("te", vec![0], "big", 1);
    assert!(!cache.insert(big.clone(), embedding(150)));
    let s = cache.stats();
    assert_eq!(s.oversized_skips, 1);
    assert_eq!(s.entries, 2, "oversized insert must not add an entry");
    assert!(s.used_bytes <= s.max_bytes);
    // Existing entries remain fully functional after the oversized rejection.
    assert!(cache.get(&k3).is_some());
    assert!(cache.get(&k1).is_some() || cache.get(&k2).is_some());

    // Zero-byte payloads are rejected without counting as oversized skips.
    let zero = key("te", vec![0], "zero", 1);
    assert!(!cache.insert(zero.clone(), embedding(0)));
    assert_eq!(cache.stats().oversized_skips, 1);
    assert_eq!(cache.stats().entries, s.entries);
}

#[test]
fn zero_entry_cap_rejects_all_inserts() {
    let mut cache = PromptEmbeddingCache::with_limits(1024, 0);
    let k = key("te", vec![0], "x", 1);
    assert!(!cache.insert(k.clone(), embedding(16)));
    let s = cache.stats();
    assert_eq!(s.entries, 0);
    assert_eq!(s.used_bytes, 0);
    assert_eq!(s.oversized_skips, 0);
}

#[test]
fn overwrite_and_clear_accounting() {
    let mut cache = PromptEmbeddingCache::new(1000);
    let k = key("te", vec![0], "same prompt", 2);

    assert!(cache.insert(k.clone(), embedding(100)));
    // Overwrite with a smaller payload: used_bytes must track the new size exactly.
    assert!(cache.insert(k.clone(), embedding(30)));
    let s = cache.stats();
    assert_eq!(s.entries, 1, "overwrite must not duplicate the entry");
    assert_eq!(s.used_bytes, 30);

    // Overwrite with a larger payload still respects the cap via eviction.
    assert!(cache.insert(k.clone(), embedding(70)));
    assert_eq!(cache.stats().used_bytes, 70);
    assert_eq!(cache.stats().entries, 1);

    // Hits/misses recorded before clear survive; residency is fully released.
    assert!(cache.get(&k).is_some());
    let hits_before = cache.stats().hits;
    cache.clear();
    let s = cache.stats();
    assert_eq!(s.entries, 0);
    assert_eq!(s.used_bytes, 0);
    assert_eq!(
        s.hits, hits_before,
        "clear must not reset telemetry counters"
    );
    assert!(cache.get(&k).is_none(), "cleared cache misses");
}

// ---------------------------------------------------------------------------
// prompt_cache: 500-op deterministic fuzz with exact mirror cross-check
// ---------------------------------------------------------------------------

#[test]
fn fuzz_500_ops_deterministic_conservation() {
    const MAX_BYTES: usize = 1000;
    const MAX_ENTRIES: usize = 8;

    let mut cache = PromptEmbeddingCache::with_limits(MAX_BYTES, MAX_ENTRIES);
    let mut mirror = LruMirror::new(MAX_BYTES, MAX_ENTRIES);

    let pool: Vec<PromptCacheKey> = (0..12)
        .map(|i| {
            key(
                if i % 2 == 0 { "te-a" } else { "te-b" },
                vec![i as i32 % 3],
                &format!("prompt {i}"),
                (i % 3) + 1,
            )
        })
        .collect();

    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    let mut gets: u64 = 0;
    let mut inserts: u64 = 0;
    let mut oversized: u64 = 0;

    for op in 0..500u32 {
        let r = xorshift(&mut state);
        match r % 10 {
            0..=5 => {
                let k = pool[(r >> 8) as usize % pool.len()].clone();
                let base_size = if r % 100 < 80 {
                    1 + ((r >> 16) as usize % 300)
                } else {
                    MAX_BYTES + 1 + ((r >> 16) as usize % 50) // oversized probe
                };
                let size = if ((r >> 24) as usize).is_multiple_of(10) {
                    0
                } else {
                    base_size
                };
                let expected_ok = size > 0 && size <= MAX_BYTES;
                let inserted = cache.insert(k.clone(), embedding(size));
                inserts += 1;
                if size > MAX_BYTES {
                    oversized += 1;
                }
                assert_eq!(inserted, expected_ok, "op {op}: insert return mismatch");
                if inserted {
                    mirror.insert(k, size);
                }
            }
            6..=8 => {
                let k = &pool[(r >> 8) as usize % pool.len()];
                let hit = cache.get(k).is_some();
                gets += 1;
                if hit {
                    mirror.bump(k);
                }
            }
            _ => {
                cache.clear();
                mirror.clear();
            }
        }

        // Invariants checked after every single operation.
        let s = cache.stats();
        assert!(s.used_bytes <= s.max_bytes, "op {op}: byte budget violated");
        assert!(s.entries <= MAX_ENTRIES, "op {op}: entry cap violated");
        assert_eq!(s.entries, mirror.len(), "op {op}: entry count diverged");
        assert_eq!(
            s.used_bytes,
            mirror.used_bytes(),
            "op {op}: byte accounting diverged"
        );
        assert_eq!(
            s.evictions,
            mirror.evictions(),
            "op {op}: eviction count diverged"
        );
        assert_eq!(
            s.hits + s.misses,
            gets,
            "op {op}: hit/miss accounting diverged"
        );
        assert_eq!(
            s.oversized_skips, oversized,
            "op {op}: oversized-skip accounting diverged"
        );
    }

    // Final consistency: hits + misses equals total gets, entries fit both caps.
    let s = cache.stats();
    assert!(inserts > 0, "fuzz loop never exercised the insert path");
    assert_eq!(s.hits + s.misses, gets);
    assert!(s.used_bytes <= MAX_BYTES);
    assert!(s.entries <= MAX_ENTRIES);
}

// ---------------------------------------------------------------------------
// tokenizer: pure functions (always available, feature-independent)
// ---------------------------------------------------------------------------

#[test]
fn constants_are_official() {
    assert_eq!(QWEN3_PAD_TOKEN_ID, 151_643);
    assert_eq!(DEFAULT_KLEIN_SEQ_LEN, 512);
}

#[test]
fn format_prompt_templates_and_empty_string() {
    // Klein template: exact official chat wrapper with trimmed, CRLF-normalized prompt.
    assert_eq!(
        format_prompt("hello", PromptTemplate::Flux2KleinQwen3),
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    // Empty / whitespace-only prompts trim to nothing inside the template.
    let empty_klein = format_prompt("  \r\n ", PromptTemplate::Flux2KleinQwen3);
    assert!(empty_klein.contains("user\n<|im_end|>"));
    assert_eq!(format_prompt("", PromptTemplate::Raw), "");
    // Raw template only normalizes line endings.
    assert_eq!(format_prompt("a\r\nb", PromptTemplate::Raw), "a\nb");
    // Unicode (Vietnamese diacritics, CJK, 4-byte emoji) passes through verbatim.
    let uni = "Xin chào — 你好 🎨";
    assert_eq!(format_prompt(uni, PromptTemplate::Raw), uni);
    assert!(format_prompt(uni, PromptTemplate::Flux2KleinQwen3).contains(uni));
}

#[test]
fn pad_or_truncate_padding_truncation_and_empty() {
    let pad = QWEN3_PAD_TOKEN_ID;

    // Padding: short input right-padded with pad id and zeroed mask tail.
    let (ids, mask, real) = pad_or_truncate(&[10, 20, 30], 5, pad);
    assert_eq!(real, 3);
    assert_eq!(ids, vec![10, 20, 30, pad, pad]);
    assert_eq!(mask, vec![1, 1, 1, 0, 0]);

    // Truncation: long input clipped to seq_len.
    let (ids, mask, real) = pad_or_truncate(&[1, 2, 3, 4, 5], 3, pad);
    assert_eq!(real, 3);
    assert_eq!(ids, vec![1, 2, 3]);
    assert_eq!(mask, vec![1, 1, 1]);

    // Empty raw ids: fully padded output.
    let (ids, mask, real) = pad_or_truncate(&[], 4, pad);
    assert_eq!(real, 0);
    assert_eq!(ids, vec![pad; 4]);
    assert_eq!(mask, vec![0u8; 4]);

    // Zero seq_len edge: empty vectors, zero real tokens (encode rejects this separately).
    let (ids, mask, real) = pad_or_truncate(&[1], 0, pad);
    assert_eq!(real, 0);
    assert!(ids.is_empty());
    assert!(mask.is_empty());
}

#[test]
fn unloaded_bridge_and_invalid_seq_len_errors_never_panic() {
    let bridge = TokenizerBridge::unloaded();
    assert_eq!(bridge.mode(), TokenizerMode::Unloaded);
    assert_eq!(bridge.path(), None);
    assert_eq!(bridge.pad_token_id(), QWEN3_PAD_TOKEN_ID);

    // seq_len == 0 is rejected first, regardless of load state.
    let err = bridge
        .encode("anything", PromptTemplate::Raw, 0)
        .expect_err("zero seq_len must error");
    assert!(matches!(err, TokenizerError::ZeroSeqLen));
    assert!(!err.to_string().is_empty());

    // Unloaded bridge cannot encode at all.
    let err = bridge
        .encode(
            "hello",
            PromptTemplate::Flux2KleinQwen3,
            DEFAULT_KLEIN_SEQ_LEN,
        )
        .expect_err("unloaded bridge must error");
    assert!(matches!(
        err,
        TokenizerError::NotLoaded | TokenizerError::FeatureDisabled
    ));

    // Missing file path yields a clean Err with a non-empty message (no panic).
    let err = TokenizerBridge::from_file(Path::new("/definitely/missing/tokenizer.json"))
        .err()
        .expect("missing tokenizer.json must error");
    assert!(!err.to_string().is_empty());

    // A directory path is also a clean Err.
    let err = TokenizerBridge::from_file(Path::new(env!("CARGO_MANIFEST_DIR")))
        .err()
        .expect("directory path must error");
    assert!(!err.to_string().is_empty());
}

// ---------------------------------------------------------------------------
// tokenizer: loaded-bridge edges (requires the default `hf-tokenizer` feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "hf-tokenizer")]
const TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "[UNK]": 0, "hello": 1, "world": 2, "Xin": 3, "chào": 4, "tiếng": 5,
      "Việt": 6, "Nam": 7, "你好": 8, "世界": 9, "\ud83c\udfa8": 10, "art": 11,
      "a": 12, "b": 13
    },
    "unk_token": "[UNK]"
  }
}"#;

#[cfg(feature = "hf-tokenizer")]
fn loaded_bridge() -> TokenizerBridge {
    TokenizerBridge::from_json_bytes(TOKENIZER_JSON.as_bytes()).expect("valid tokenizer.json")
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn loaded_bridge_metadata_and_invalid_inputs() {
    let bridge = loaded_bridge();
    assert_eq!(bridge.mode(), TokenizerMode::HuggingFace);
    assert_eq!(bridge.path(), None, "from_json_bytes has no backing path");
    // No <|endoftext|>/<pad> in the vocab -> falls back to the official constant.
    assert_eq!(bridge.pad_token_id(), QWEN3_PAD_TOKEN_ID);

    // Invalid JSON payloads return clean Errs (zero panics).
    for bad in ["", "{ not json", "{\"version\": \"1.0\"}"] {
        let err = TokenizerBridge::from_json_bytes(bad.as_bytes())
            .err()
            .expect("invalid tokenizer.json must error");
        assert!(matches!(err, TokenizerError::LoadFailed { .. }));
        assert!(!err.to_string().is_empty());
    }

    // Missing file path under the hf feature yields LoadFailed with the path echoed.
    let err = TokenizerBridge::from_file(Path::new("/definitely/missing/tokenizer.json"))
        .err()
        .expect("missing file must error");
    match err {
        TokenizerError::LoadFailed { path, detail } => {
            assert!(path.contains("tokenizer.json"));
            assert!(!detail.is_empty());
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }

    // Zero seq_len still wins over everything else on a loaded bridge.
    let err = bridge
        .encode("hello", PromptTemplate::Raw, 0)
        .expect_err("zero seq_len must error");
    assert!(matches!(err, TokenizerError::ZeroSeqLen));
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn loaded_bridge_temp_file_roundtrip() {
    let path = std::env::temp_dir().join(format!(
        "fdit_cache_tok_edges_{}_tokenizer.json",
        std::process::id()
    ));
    fs::write(&path, TOKENIZER_JSON).expect("write temp tokenizer.json");

    let bridge = TokenizerBridge::from_file(&path).expect("load from temp file");
    assert_eq!(bridge.mode(), TokenizerMode::HuggingFace);
    assert_eq!(bridge.path(), Some(path.as_path()));
    let enc = bridge
        .encode("hello world", PromptTemplate::Raw, 4)
        .expect("encode after file load");
    assert_eq!(enc.token_ids[..2], [1, 2]);

    fs::remove_file(&path).ok();
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn encode_unicode_scripts_emoji_and_padding() {
    let bridge = loaded_bridge();
    let pad = QWEN3_PAD_TOKEN_ID;

    // ASCII.
    let enc = bridge
        .encode("hello world", PromptTemplate::Raw, 8)
        .unwrap();
    assert_eq!(enc.token_ids.len(), 8);
    assert_eq!(enc.attn_mask.len(), 8);
    assert_eq!(enc.real_tokens, 2);
    assert_eq!(enc.token_ids[..2], [1, 2]);
    assert!(enc.token_ids[2..].iter().all(|&id| id == pad));
    assert_eq!(enc.attn_mask.iter().sum::<u8>(), 2);
    assert_eq!(enc.mode, TokenizerMode::HuggingFace);

    // Vietnamese UTF-8 diacritics.
    let enc = bridge
        .encode("Xin chào tiếng Việt Nam", PromptTemplate::Raw, 8)
        .unwrap();
    assert_eq!(enc.real_tokens, 5);
    assert_eq!(enc.token_ids[..5], [3, 4, 5, 6, 7]);

    // CJK.
    let enc = bridge.encode("你好 世界", PromptTemplate::Raw, 4).unwrap();
    assert_eq!(enc.real_tokens, 2);
    assert_eq!(enc.token_ids[..2], [8, 9]);

    // 4-byte emoji.
    let enc = bridge.encode("🎨 art", PromptTemplate::Raw, 4).unwrap();
    assert_eq!(enc.real_tokens, 2);
    assert_eq!(enc.token_ids[..2], [10, 11]);

    // Empty string: fully padded, zero real tokens, no panic.
    let enc = bridge.encode("", PromptTemplate::Raw, 4).unwrap();
    assert_eq!(enc.real_tokens, 0);
    assert_eq!(enc.formatted_prompt, "");
    assert!(enc.token_ids.iter().all(|&id| id == pad));
    assert!(enc.attn_mask.iter().all(|&m| m == 0));

    // Exact-fit boundary: seq_len == real token count leaves no padding.
    let enc = bridge
        .encode("hello world", PromptTemplate::Raw, 2)
        .unwrap();
    assert_eq!(enc.real_tokens, 2);
    assert_eq!(enc.token_ids, vec![1, 2]);
    assert_eq!(enc.attn_mask, vec![1, 1]);
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn encode_truncation_and_very_long_prompt_bounds() {
    let bridge = loaded_bridge();

    // Truncation: more tokens than seq_len clips to exactly seq_len with full mask.
    let enc = bridge
        .encode("hello world hello world hello", PromptTemplate::Raw, 3)
        .unwrap();
    assert_eq!(enc.token_ids.len(), 3);
    assert_eq!(enc.attn_mask.len(), 3);
    assert_eq!(enc.real_tokens, 3);
    assert!(enc.attn_mask.iter().all(|&m| m == 1));

    // Very long prompt (600 words) against the default Klein seq_len of 512.
    let long = "hello ".repeat(600);
    let enc = bridge
        .encode(&long, PromptTemplate::Raw, DEFAULT_KLEIN_SEQ_LEN)
        .unwrap();
    assert_eq!(enc.token_ids.len(), DEFAULT_KLEIN_SEQ_LEN);
    assert_eq!(enc.attn_mask.len(), DEFAULT_KLEIN_SEQ_LEN);
    assert_eq!(enc.real_tokens, DEFAULT_KLEIN_SEQ_LEN);

    // Same long prompt through the Klein template stays within bounds too.
    let enc = bridge
        .encode(
            &long,
            PromptTemplate::Flux2KleinQwen3,
            DEFAULT_KLEIN_SEQ_LEN,
        )
        .unwrap();
    assert_eq!(enc.token_ids.len(), DEFAULT_KLEIN_SEQ_LEN);
    assert_eq!(enc.attn_mask.len(), DEFAULT_KLEIN_SEQ_LEN);
    assert!(enc.real_tokens <= DEFAULT_KLEIN_SEQ_LEN);
    assert_eq!(
        enc.formatted_prompt,
        format_prompt(&long, PromptTemplate::Flux2KleinQwen3)
    );

    // Single-token budget edge case.
    let enc = bridge
        .encode("hello world", PromptTemplate::Raw, 1)
        .unwrap();
    assert_eq!(enc.token_ids.len(), 1);
    assert_eq!(enc.real_tokens, 1);
}
