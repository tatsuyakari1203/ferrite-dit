//! Bounded, byte-budgeted Prompt Embedding LRU Cache (`256 MiB` default).
//!
//! Caches encoded BF16 hidden-state buffers (`[1, seq_len, num_extract * hidden_size]`) keyed by
//! `(te_model_id, extract_layers, normalized_prompt, seq_len)` so seed, slider, and LUT reruns
//! skip the Text Encoder completely (`0.00 ms` TE cost).

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Default byte budget (`256 MiB` — holds ~21 FLUX.2 Klein 9B `512 × 12288` BF16 prompts).
pub const DEFAULT_PROMPT_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Default sanity cap on resident entries to bound metadata memory regardless of entry size.
pub const DEFAULT_PROMPT_CACHE_MAX_ENTRIES: usize = 512;

/// Normalize prompt text for cache key stability (consistent CRLF -> LF, trimmed outer whitespace).
/// Preserves interior punctuation, casing, and Unicode verbatim so semantically distinct prompts
/// never collide.
pub fn normalize_prompt(raw: &str) -> String {
    raw.replace("\r\n", "\n").trim().to_string()
}

/// Exact lookup key for a cached Text Encoder embedding tensor.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PromptCacheKey {
    pub te_model_id: String,
    pub extract_layers: Vec<i32>,
    pub normalized_prompt: String,
    pub seq_len: u32,
}

impl PromptCacheKey {
    pub fn new(
        te_model_id: impl Into<String>,
        extract_layers: impl Into<Vec<i32>>,
        prompt: &str,
        seq_len: u32,
    ) -> Self {
        Self {
            te_model_id: te_model_id.into(),
            extract_layers: extract_layers.into(),
            normalized_prompt: normalize_prompt(prompt),
            seq_len,
        }
    }
}

/// Cached BF16 embedding payload stored as raw little-endian bytes (`u16` BF16 elements × 2).
#[derive(Debug, Clone)]
pub struct CachedEmbedding {
    /// Raw BF16 bytes (`len == seq_len * out_dim * 2`).
    pub bf16_bytes: Arc<[u8]>,
    pub seq_len: u32,
    pub out_dim: u32,
    pub real_tokens: u32,
}

impl CachedEmbedding {
    pub fn new(bf16_bytes: Vec<u8>, seq_len: u32, out_dim: u32, real_tokens: u32) -> Self {
        Self {
            bf16_bytes: Arc::from(bf16_bytes.into_boxed_slice()),
            seq_len,
            out_dim,
            real_tokens,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.bf16_bytes.len()
    }
}

/// Snapshot telemetry for UI/API inspection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub oversized_skips: u64,
}

struct CacheEntry {
    value: CachedEmbedding,
    last_tick: u64,
}

/// Deterministic LRU cache with exact `used_bytes` conservation.
///
/// Entries larger than `max_bytes` are cleanly rejected (returning `false` from `insert`) without
/// evicting any existing resident entries.
pub struct PromptEmbeddingCache {
    max_bytes: usize,
    max_entries: usize,
    used_bytes: usize,
    tick: u64,
    map: HashMap<PromptCacheKey, CacheEntry>,
    hits: u64,
    misses: u64,
    evictions: u64,
    oversized_skips: u64,
}

impl Default for PromptEmbeddingCache {
    fn default() -> Self {
        Self::new(DEFAULT_PROMPT_CACHE_BYTES)
    }
}

impl PromptEmbeddingCache {
    pub fn new(max_bytes: usize) -> Self {
        Self::with_limits(max_bytes, DEFAULT_PROMPT_CACHE_MAX_ENTRIES)
    }

    pub fn with_limits(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            max_bytes,
            max_entries,
            used_bytes: 0,
            tick: 0,
            map: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            oversized_skips: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Look up `key`; updates LRU recency on hit and returns a cheap `Arc`-backed clone.
    pub fn get(&mut self, key: &PromptCacheKey) -> Option<CachedEmbedding> {
        if self.map.contains_key(key) {
            let t = self.next_tick();
            if let Some(entry) = self.map.get_mut(key) {
                entry.last_tick = t;
                self.hits += 1;
                return Some(entry.value.clone());
            }
        }
        self.misses += 1;
        None
    }

    /// Insert or replace `key`. Returns `true` if cached, `false` if `value.byte_len() == 0`,
    /// `max_entries == 0`, or `value.byte_len() > max_bytes` (leaving existing entries untouched).
    pub fn insert(&mut self, key: PromptCacheKey, value: CachedEmbedding) -> bool {
        let new_bytes = value.byte_len();
        if new_bytes == 0 || self.max_entries == 0 {
            return false;
        }
        if new_bytes > self.max_bytes {
            self.oversized_skips += 1;
            return false;
        }

        if let Some(old) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.value.byte_len());
        }

        while self.used_bytes.saturating_add(new_bytes) > self.max_bytes
            || self.map.len() >= self.max_entries
        {
            let Some(victim_key) = self
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_tick)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.map.remove(&victim_key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.value.byte_len());
                self.evictions += 1;
            }
        }

        let t = self.next_tick();
        self.used_bytes = self.used_bytes.saturating_add(new_bytes);
        self.map.insert(
            key,
            CacheEntry {
                value,
                last_tick: t,
            },
        );
        true
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.used_bytes = 0;
    }

    pub fn stats(&self) -> PromptCacheStats {
        PromptCacheStats {
            entries: self.map.len(),
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            oversized_skips: self.oversized_skips,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_key(prompt: &str) -> PromptCacheKey {
        PromptCacheKey::new("qwen3-8b-nvfp4", vec![9, 18, 27], prompt, 512)
    }

    fn mk_emb(bytes: usize, tag: u8) -> CachedEmbedding {
        CachedEmbedding::new(vec![tag; bytes], 512, 12288, 24)
    }

    #[test]
    fn lru_hit_miss_normalization_and_eviction() {
        let mut cache = PromptEmbeddingCache::new(100);
        let k1 = mk_key("  golden hour portrait\r\n");
        let k2 = mk_key("tokyo rainy dusk");
        let k3 = mk_key("seoul wool coat");

        assert!(cache.insert(k1.clone(), mk_emb(40, 1)));
        assert!(cache.insert(k2.clone(), mk_emb(40, 2)));
        assert_eq!(cache.stats().used_bytes, 80);

        // Equivalent prompt after CRLF + trim normalization must hit and refresh recency of k1.
        let hit = cache
            .get(&mk_key("golden hour portrait"))
            .expect("normalized hit");
        assert_eq!(hit.bf16_bytes[0], 1);

        // Inserting 40 B pushes total to 120 > 100 -> must evict k2 (LRU), NOT k1!
        assert!(cache.insert(k3.clone(), mk_emb(40, 3)));
        assert_eq!(cache.stats().used_bytes, 80);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());

        // Distinct extract_layers or seq_len must NOT collide.
        let diff_layers =
            PromptCacheKey::new("qwen3-8b-nvfp4", vec![2, 5, 8], "golden hour portrait", 512);
        assert!(cache.get(&diff_layers).is_none());
    }

    #[test]
    fn oversized_entry_rejected_without_evicting_resident_entries() {
        let mut cache = PromptEmbeddingCache::new(64);
        assert!(cache.insert(mk_key("keep"), mk_emb(32, 7)));
        assert!(!cache.insert(mk_key("huge"), mk_emb(128, 9)));
        let st = cache.stats();
        assert_eq!(st.entries, 1);
        assert_eq!(st.used_bytes, 32);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.oversized_skips, 1);
        assert!(cache.get(&mk_key("keep")).is_some());
    }

    #[test]
    fn replacing_existing_key_conserves_used_bytes() {
        let mut cache = PromptEmbeddingCache::new(100);
        let k = mk_key("same");
        assert!(cache.insert(k.clone(), mk_emb(60, 1)));
        assert!(cache.insert(k.clone(), mk_emb(30, 2)));
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().used_bytes, 30);
        assert_eq!(cache.get(&k).unwrap().bf16_bytes[0], 2);
    }

    #[test]
    fn zero_byte_entry_rejected_without_evicting() {
        let mut cache = PromptEmbeddingCache::new(100);
        assert!(cache.insert(mk_key("resident"), mk_emb(64, 5)));
        assert!(!cache.insert(mk_key("empty"), CachedEmbedding::new(Vec::new(), 512, 0, 0)));
        let st = cache.stats();
        assert_eq!(st.entries, 1);
        assert_eq!(st.used_bytes, 64);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.oversized_skips, 0);
        assert!(cache.get(&mk_key("empty")).is_none());
        assert!(cache.get(&mk_key("resident")).is_some());
    }

    #[test]
    fn max_entries_cap_evicts_lru_even_within_byte_budget() {
        let mut cache = PromptEmbeddingCache::with_limits(1024, 2);
        let k1 = mk_key("one");
        let k2 = mk_key("two");
        let k3 = mk_key("three");
        assert!(cache.insert(k1.clone(), mk_emb(8, 1)));
        assert!(cache.insert(k2.clone(), mk_emb(8, 2)));
        // Touch k1 so k2 is LRU.
        assert!(cache.get(&k1).is_some());
        assert!(cache.insert(k3.clone(), mk_emb(8, 3)));
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().used_bytes, 16);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
    }
}
