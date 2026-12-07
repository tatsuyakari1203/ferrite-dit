//! Standalone edge-case integration tests for `ferrite_studio_core::tokenizer`:
//! template formatting, special tokens, UTF-8/CJK/Vietnamese/emoji prompts,
//! padding/truncation boundaries, serde round-trips, and error handling on
//! missing/corrupt tokenizer files with a LIFO `Drop` cleanup guard.
//!
//! Complements (does not duplicate) `cache_tok_edges.rs`. Zero GPU/CUDA calls,
//! zero fake local stubs, fully deterministic.

#![deny(clippy::all)]

use std::fs;
use std::path::{Path, PathBuf};

use ferrite_studio_core::tokenizer::{
    DEFAULT_KLEIN_SEQ_LEN, PromptTemplate, QWEN3_PAD_TOKEN_ID, TokenizerBridge, TokenizerError,
    TokenizerMode, format_prompt, pad_or_truncate,
};

// ---------------------------------------------------------------------------
// Temp path guard: removes tracked paths in reverse (LIFO) order so child
// files are gone before their parent dirs, then the root must be absent.
// ---------------------------------------------------------------------------

struct TempPaths(Vec<PathBuf>);

impl TempPaths {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn track(&mut self, path: PathBuf) -> PathBuf {
        self.0.push(path.clone());
        path
    }
}

impl Drop for TempPaths {
    fn drop(&mut self) {
        for path in self.0.iter().rev() {
            let _ = fs::remove_file(path);
            let _ = fs::remove_dir(path);
        }
    }
}

fn temp_root(name: &str) -> (TempPaths, PathBuf) {
    let mut paths = TempPaths::new();
    let root = std::env::temp_dir().join(format!("fdit_tok_edges_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    paths.track(root.clone());
    (paths, root)
}

/// Mini tokenizer JSON with `<|endoftext|>` as pad token (id 0).
const TOK_JSON_EOT: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2,
      "user": 3, "assistant": 4, "portrait": 5, "<unk>": 6
    },
    "unk_token": "<unk>"
  }
}"#;

/// Mini tokenizer JSON without `<|endoftext|>` but with `<pad>` (id 7).
const TOK_JSON_PAD_ONLY: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 7, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 8, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 9, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<pad>": 7, "<|im_start|>": 8, "<|im_end|>": 9,
      "user": 10, "<unk>": 11
    },
    "unk_token": "<unk>"
  }
}"#;

// ---------------------------------------------------------------------------
// Template formatting edges (pure functions)
// ---------------------------------------------------------------------------

#[test]
fn klein_template_trims_and_normalizes_crlf() {
    let out = format_prompt(
        "  \r\n editorial portrait \r\n ",
        PromptTemplate::Flux2KleinQwen3,
    );
    assert_eq!(
        out,
        "<|im_start|>user\neditorial portrait<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn klein_template_whitespace_only_prompt_becomes_empty_body() {
    let out = format_prompt("   \r\n\t  ", PromptTemplate::Flux2KleinQwen3);
    assert!(out.starts_with("<|im_start|>user\n<|im_end|>"));
    assert!(out.ends_with("</think>\n\n"));
}

#[test]
fn raw_template_never_trims_or_adds_tags() {
    let out = format_prompt("  hi\r\nthere  ", PromptTemplate::Raw);
    assert_eq!(out, "  hi\nthere  ");
}

#[test]
fn klein_template_passes_embedded_special_tags_through() {
    let out = format_prompt("a <|im_start|> b", PromptTemplate::Flux2KleinQwen3);
    assert!(out.contains("a <|im_start|> b"));
    assert!(out.starts_with("<|im_start|>user\n"));
}

// ---------------------------------------------------------------------------
// Padding / truncation edges (pure functions)
// ---------------------------------------------------------------------------

#[test]
fn pad_or_truncate_exact_fit_and_single_slot() {
    let (ids, mask, real) = pad_or_truncate(&[1, 2], 2, QWEN3_PAD_TOKEN_ID);
    assert_eq!((ids, mask, real), (vec![1, 2], vec![1u8, 1], 2));

    let (ids1, mask1, real1) = pad_or_truncate(&[], 1, QWEN3_PAD_TOKEN_ID);
    assert_eq!(
        (ids1, mask1, real1),
        (vec![QWEN3_PAD_TOKEN_ID], vec![0u8], 0)
    );
}

#[test]
fn pad_or_truncate_truncates_to_seq_len_only() {
    let (ids, mask, real) = pad_or_truncate(
        &[5; DEFAULT_KLEIN_SEQ_LEN + 8],
        DEFAULT_KLEIN_SEQ_LEN - 1,
        QWEN3_PAD_TOKEN_ID,
    );
    assert_eq!(real, DEFAULT_KLEIN_SEQ_LEN - 1);
    assert_eq!(ids.len(), DEFAULT_KLEIN_SEQ_LEN - 1);
    assert_eq!(
        mask.iter().filter(|&&m| m == 1).count(),
        DEFAULT_KLEIN_SEQ_LEN - 1
    );
    assert!(
        ids[DEFAULT_KLEIN_SEQ_LEN - 1..]
            .iter()
            .all(|&id| id == QWEN3_PAD_TOKEN_ID)
    );
}

// ---------------------------------------------------------------------------
// Serde round-trips
// ---------------------------------------------------------------------------

#[test]
fn prompt_template_serde_uses_snake_case_wire_names() {
    let json = serde_json::to_string(&PromptTemplate::Flux2KleinQwen3).expect("serialize");
    assert_eq!(json, "\"flux2_klein_qwen3\"");
    let back: PromptTemplate = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, PromptTemplate::Flux2KleinQwen3);

    let raw = serde_json::to_value(PromptTemplate::Raw).expect("serialize raw");
    assert_eq!(raw, serde_json::json!("raw"));
    assert_eq!(
        serde_json::from_value::<PromptTemplate>(raw).expect("deserialize raw"),
        PromptTemplate::Raw
    );
}

#[test]
fn tokenizer_mode_serde_uses_lowercase_wire_names() {
    assert_eq!(
        serde_json::to_value(TokenizerMode::HuggingFace).expect("serialize"),
        serde_json::json!("huggingface")
    );
    assert_eq!(
        serde_json::to_value(TokenizerMode::Unloaded).expect("serialize"),
        serde_json::json!("unloaded")
    );
    let back: TokenizerMode = serde_json::from_str("\"unloaded\"").expect("deserialize mode");
    assert_eq!(back, TokenizerMode::Unloaded);
}

#[test]
fn encoded_prompt_serde_roundtrip_preserves_all_fields() {
    let enc = ferrite_studio_core::tokenizer::EncodedPrompt {
        token_ids: vec![1, 2, QWEN3_PAD_TOKEN_ID],
        attn_mask: vec![1, 1, 0],
        real_tokens: 2,
        formatted_prompt: "<|im_start|>user\nhi<|im_end|>\n".to_string(),
        mode: TokenizerMode::HuggingFace,
    };
    let json = serde_json::to_string(&enc).expect("serialize");
    let back: ferrite_studio_core::tokenizer::EncodedPrompt =
        serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.token_ids, enc.token_ids);
    assert_eq!(back.attn_mask, enc.attn_mask);
    assert_eq!(back.real_tokens, enc.real_tokens);
    assert_eq!(back.formatted_prompt, enc.formatted_prompt);
    assert_eq!(back.mode, TokenizerMode::HuggingFace);
}

// ---------------------------------------------------------------------------
// Bridge error handling on missing / corrupt files (hf-tokenizer feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "hf-tokenizer")]
#[test]
fn from_file_missing_path_errors_with_load_failed() {
    let err = TokenizerBridge::from_file(Path::new("/definitely/missing/tok_edges.json"))
        .err()
        .expect("missing file must error");
    match err {
        TokenizerError::LoadFailed { path, detail } => {
            assert!(path.contains("tok_edges.json"));
            assert!(!detail.is_empty());
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn from_file_corrupt_json_errors_and_temp_root_is_cleaned() {
    let (mut paths, root) = temp_root("corrupt");
    let file = root.join("tokenizer.json");
    fs::write(&file, b"{ not valid json").expect("write corrupt file");
    paths.track(file.clone());

    let err = TokenizerBridge::from_file(&file)
        .err()
        .expect("corrupt json must error");
    assert!(matches!(err, TokenizerError::LoadFailed { .. }));

    drop(paths);
    assert!(!root.exists(), "LIFO Drop guard must remove the temp root");
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn from_file_valid_tokenizer_tracks_path_and_encodes() {
    let (mut paths, root) = temp_root("valid");
    let file = root.join("tokenizer.json");
    fs::write(&file, TOK_JSON_EOT.as_bytes()).expect("write tokenizer.json");
    paths.track(file.clone());

    let bridge = TokenizerBridge::from_file(&file).expect("load valid tokenizer");
    assert_eq!(bridge.mode(), TokenizerMode::HuggingFace);
    assert_eq!(bridge.path(), Some(file.as_path()));
    assert_eq!(bridge.pad_token_id(), 0);

    let enc = bridge
        .encode("portrait", PromptTemplate::Flux2KleinQwen3, 8)
        .expect("encode");
    assert_eq!(enc.token_ids.len(), 8);
    assert_eq!(enc.attn_mask.len(), 8);
    assert!(enc.real_tokens >= 4 && enc.real_tokens <= 8);

    drop(paths);
    assert!(!root.exists(), "LIFO Drop guard must remove the temp root");
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn pad_token_falls_back_to_pad_then_default_constant() {
    let eot = TokenizerBridge::from_json_bytes(TOK_JSON_EOT.as_bytes()).expect("eot tok");
    assert_eq!(eot.pad_token_id(), 0);

    let pad_only = TokenizerBridge::from_json_bytes(TOK_JSON_PAD_ONLY.as_bytes()).expect("pad tok");
    assert_eq!(pad_only.pad_token_id(), 7);

    let neither = TokenizerBridge::from_json_bytes(
        r#"{
          "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
          "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null, "decoder": null,
          "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}
        }"#
        .as_bytes(),
    )
    .expect("no-special tok");
    assert_eq!(neither.pad_token_id(), QWEN3_PAD_TOKEN_ID);
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn encode_zero_seq_len_errors_on_loaded_bridge() {
    let bridge = TokenizerBridge::from_json_bytes(TOK_JSON_EOT.as_bytes()).expect("load tok");
    let err = bridge
        .encode("portrait", PromptTemplate::Flux2KleinQwen3, 0)
        .err()
        .expect("seq_len 0 must error");
    assert!(matches!(err, TokenizerError::ZeroSeqLen));
}

#[test]
fn encode_unloaded_bridge_errors_not_loaded() {
    let bridge = TokenizerBridge::default();
    assert_eq!(bridge.mode(), TokenizerMode::Unloaded);
    assert_eq!(bridge.pad_token_id(), QWEN3_PAD_TOKEN_ID);
    assert!(bridge.path().is_none());
    let err = bridge
        .encode("anything", PromptTemplate::Raw, DEFAULT_KLEIN_SEQ_LEN)
        .err()
        .expect("unloaded bridge must error");
    assert!(matches!(err, TokenizerError::NotLoaded));
}

// ---------------------------------------------------------------------------
// UTF-8 / CJK / Vietnamese / emoji encoding edges (loaded bridge)
// ---------------------------------------------------------------------------

#[cfg(feature = "hf-tokenizer")]
#[test]
fn encode_multibyte_scripts_and_emoji_keep_mask_consistent() {
    let bridge = TokenizerBridge::from_json_bytes(TOK_JSON_EOT.as_bytes()).expect("load tok");
    let prompts = [
        "日本語のポートレート",       // CJK
        "chân dung Việt Nam",         // Vietnamese diacritics
        "🌸✨ editorial portrait 🎨", // emoji + ASCII
        "é\u{301}\u{0301}",           // combining marks after e-acute
    ];
    for prompt in prompts {
        let enc = bridge
            .encode(prompt, PromptTemplate::Flux2KleinQwen3, 16)
            .expect("encode multibyte prompt");
        assert_eq!(enc.token_ids.len(), 16);
        assert_eq!(enc.attn_mask.len(), 16);
        assert!(enc.real_tokens >= 4 && enc.real_tokens <= 16);
        assert_eq!(
            enc.attn_mask[..enc.real_tokens].iter().sum::<u8>(),
            enc.real_tokens as u8
        );
        assert!(enc.attn_mask[enc.real_tokens..].iter().all(|&m| m == 0));
        assert!(
            enc.token_ids[enc.real_tokens..]
                .iter()
                .all(|&id| id == bridge.pad_token_id())
        );
        assert!(enc.formatted_prompt.contains(prompt));
    }
}

#[cfg(feature = "hf-tokenizer")]
#[test]
fn encode_raw_template_skips_chat_tags_for_unicode_prompts() {
    let bridge = TokenizerBridge::from_json_bytes(TOK_JSON_EOT.as_bytes()).expect("load tok");
    let enc = bridge
        .encode("越南語 日本語 🌏", PromptTemplate::Raw, 12)
        .expect("encode raw unicode");
    assert!(!enc.formatted_prompt.contains("<|im_start|>"));
    assert_eq!(enc.formatted_prompt, "越南語 日本語 🌏");
    assert_eq!(enc.token_ids.len(), 12);
    assert!(enc.real_tokens > 0 && enc.real_tokens <= 12);
}
