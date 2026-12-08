//! Pure-Rust HuggingFace `tokenizer.json` bridge & FLUX.2 Klein prompt formatter.
//!
//! Uses `tokenizers` with the pure-Rust `fancy-regex` backend (zero `onig` C compilation on
//! Windows MSVC) when built with default feature `hf-tokenizer`. Applies the official FLUX.2 Klein
//! Qwen3 chat template (`enable_thinking=False`, right-padded to `seq_len` with `<|endoftext|>`
//! token ID `151643`) and emits `(Vec<i32> token_ids, Vec<u8> attn_mask)` matching
//! `fdit_qwen3_te_encode_ids` directly.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Official Qwen3 `<|endoftext|>` / pad token ID used for right-padding FLUX.2 Klein prompts.
pub const QWEN3_PAD_TOKEN_ID: i32 = 151_643;
/// Default FLUX.2 Klein prompt sequence length.
pub const DEFAULT_KLEIN_SEQ_LEN: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PromptTemplate {
    /// Official FLUX.2 Klein Qwen3 chat template (`enable_thinking = False`).
    #[default]
    Flux2KleinQwen3,
    /// Z-Image-Turbo / Base / Edit Qwen3 chat template (ComfyUI/Diffusers exact format:
    /// user turn + assistant turn opener, NO `<think>` block and NO forced 512-token padding —
    /// variable length, right-padded only when the caller requests a fixed `seq_len`).
    ZImageQwen3,
    /// Raw unmodified prompt text (for FLUX.3 / custom TEs).
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenizerMode {
    HuggingFace,
    Unloaded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodedPrompt {
    pub token_ids: Vec<i32>,
    pub attn_mask: Vec<u8>,
    pub real_tokens: usize,
    pub formatted_prompt: String,
    pub mode: TokenizerMode,
}

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("seq_len must be > 0 (got 0)")]
    ZeroSeqLen,
    #[error("no tokenizer.json loaded (drop or select a HuggingFace tokenizer.json)")]
    NotLoaded,
    #[error("failed to load tokenizer from {path}: {detail}")]
    LoadFailed { path: String, detail: String },
    #[error("tokenization failed: {0}")]
    EncodeFailed(String),
    #[error("hf-tokenizer feature disabled at compile time")]
    FeatureDisabled,
}

/// Apply the exact FLUX.2 Klein Qwen3 prompt template (`enable_thinking=False`).
pub fn format_prompt(prompt: &str, template: PromptTemplate) -> String {
    match template {
        PromptTemplate::Flux2KleinQwen3 => {
            let cleaned = prompt.replace("\r\n", "\n");
            let cleaned = cleaned.trim();
            format!(
                "<|im_start|>user\n{cleaned}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        }
        PromptTemplate::ZImageQwen3 => {
            let cleaned = prompt.replace("\r\n", "\n");
            let cleaned = cleaned.trim();
            format!("<|im_start|>user\n{cleaned}<|im_end|>\n<|im_start|>assistant\n")
        }
        PromptTemplate::Raw => prompt.replace("\r\n", "\n"),
    }
}

/// Right-pad or truncate raw token IDs to `seq_len` matching `fdit_qwen3_te_encode_ids`:
/// valid prefix entries carry `attn_mask[i] = 1`, right-padded entries carry `pad_id` and `0`.
pub fn pad_or_truncate(raw_ids: &[u32], seq_len: usize, pad_id: i32) -> (Vec<i32>, Vec<u8>, usize) {
    let real = raw_ids.len().min(seq_len);
    let mut ids = vec![pad_id; seq_len];
    let mut mask = vec![0u8; seq_len];
    for i in 0..real {
        ids[i] = raw_ids[i] as i32;
        mask[i] = 1;
    }
    (ids, mask, real)
}

/// Loaded (or unloaded) HuggingFace tokenizer handle.
pub struct TokenizerBridge {
    path: Option<PathBuf>,
    pad_token_id: i32,
    #[cfg(feature = "hf-tokenizer")]
    inner: Option<tokenizers::Tokenizer>,
}

impl Default for TokenizerBridge {
    fn default() -> Self {
        Self::unloaded()
    }
}

impl TokenizerBridge {
    pub fn unloaded() -> Self {
        Self {
            path: None,
            pad_token_id: QWEN3_PAD_TOKEN_ID,
            #[cfg(feature = "hf-tokenizer")]
            inner: None,
        }
    }

    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        #[cfg(feature = "hf-tokenizer")]
        {
            let tok =
                tokenizers::Tokenizer::from_file(path).map_err(|e| TokenizerError::LoadFailed {
                    path: path.display().to_string(),
                    detail: e.to_string(),
                })?;
            let pad_id = tok
                .token_to_id("<|endoftext|>")
                .or_else(|| tok.token_to_id("<pad>"))
                .map(|id| id as i32)
                .unwrap_or(QWEN3_PAD_TOKEN_ID);
            Ok(Self {
                path: Some(path.to_path_buf()),
                pad_token_id: pad_id,
                inner: Some(tok),
            })
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let _ = path;
            Err(TokenizerError::FeatureDisabled)
        }
    }

    #[cfg(feature = "hf-tokenizer")]
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let tok =
            tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| TokenizerError::LoadFailed {
                path: "<memory>".into(),
                detail: e.to_string(),
            })?;
        let pad_id = tok
            .token_to_id("<|endoftext|>")
            .or_else(|| tok.token_to_id("<pad>"))
            .map(|id| id as i32)
            .unwrap_or(QWEN3_PAD_TOKEN_ID);
        Ok(Self {
            path: None,
            pad_token_id: pad_id,
            inner: Some(tok),
        })
    }

    pub fn mode(&self) -> TokenizerMode {
        #[cfg(feature = "hf-tokenizer")]
        if self.inner.is_some() {
            return TokenizerMode::HuggingFace;
        }
        TokenizerMode::Unloaded
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn pad_token_id(&self) -> i32 {
        self.pad_token_id
    }

    /// Encode `prompt` with `template`, producing right-padded `(token_ids, attn_mask)` of length
    /// `seq_len` ready to pass straight into `fdit_qwen3_te_encode_ids`.
    pub fn encode(
        &self,
        prompt: &str,
        template: PromptTemplate,
        seq_len: usize,
    ) -> Result<EncodedPrompt, TokenizerError> {
        if seq_len == 0 {
            return Err(TokenizerError::ZeroSeqLen);
        }
        let formatted = format_prompt(prompt, template);
        #[cfg(feature = "hf-tokenizer")]
        {
            let tok = self.inner.as_ref().ok_or(TokenizerError::NotLoaded)?;
            // `add_special_tokens = false` because `format_prompt` already inserted special tags
            // which `tokenizers` matches via its `added_tokens` table.
            let enc = tok
                .encode(formatted.as_str(), false)
                .map_err(|e| TokenizerError::EncodeFailed(e.to_string()))?;
            let (token_ids, attn_mask, real_tokens) =
                pad_or_truncate(enc.get_ids(), seq_len, self.pad_token_id);
            Ok(EncodedPrompt {
                token_ids,
                attn_mask,
                real_tokens,
                formatted_prompt: formatted,
                mode: TokenizerMode::HuggingFace,
            })
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let _ = formatted;
            Err(TokenizerError::NotLoaded)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn klein_prompt_template_matches_qwen3_no_think() {
        let out = format_prompt("  editorial portrait\r\n", PromptTemplate::Flux2KleinQwen3);
        assert_eq!(
            out,
            "<|im_start|>user\neditorial portrait<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn zimage_qwen3_template_exact_format_and_pad_token() {
        // Pad token is the Qwen3 `<|endoftext|>` / `<|im_end|>` id used for right-padding.
        assert_eq!(QWEN3_PAD_TOKEN_ID, 151_643);
        // Exact ComfyUI/Diffusers Z-Image format: NO `<think>` block, variable length.
        let out = format_prompt("  a red fox in snow\r\n", PromptTemplate::ZImageQwen3);
        assert_eq!(
            out,
            "<|im_start|>user\na red fox in snow<|im_end|>\n<|im_start|>assistant\n"
        );
        // Empty prompt still yields the exact template skeleton.
        let empty = format_prompt("", PromptTemplate::ZImageQwen3);
        assert_eq!(
            empty,
            "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[cfg(feature = "hf-tokenizer")]
    #[test]
    fn zimage_qwen3_token_stream_is_variable_length_no_forced_padding() {
        let mini = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "user", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "assistant", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "fox", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {
              "<|endoftext|>": 0,
              "<|im_start|>": 1,
              "<|im_end|>": 2,
              "user": 3,
              "assistant": 4,
              "fox": 5,
              "<unk>": 6
            },
            "unk_token": "<unk>"
          }
        }"#;
        let bridge = TokenizerBridge::from_json_bytes(mini.as_bytes()).expect("load mini tok");
        // Variable length: encode with a small seq_len (no forced 512-token padding).
        let enc = bridge
            .encode("fox", PromptTemplate::ZImageQwen3, 8)
            .expect("encode zimage");
        // Exact formatted stream: <|im_start|> user fox <|im_end|> <|im_start|> assistant.
        assert_eq!(
            enc.formatted_prompt,
            "<|im_start|>user\nfox<|im_end|>\n<|im_start|>assistant\n"
        );
        let expect_prefix: Vec<i32> = vec![1, 3, 5, 2, 1, 4];
        assert!(enc.real_tokens >= expect_prefix.len());
        assert_eq!(&enc.token_ids[..expect_prefix.len()], &expect_prefix[..]);
        // Right-padded tail carries the pad token id and zero attention mask.
        for (i, &m) in enc.attn_mask.iter().enumerate() {
            if i >= enc.real_tokens {
                assert_eq!(m, 0);
                assert_eq!(enc.token_ids[i], bridge.pad_token_id());
            } else {
                assert_eq!(m, 1);
            }
        }
    }

    #[test]
    fn pad_and_truncate_semantics() {
        let (ids, mask, real) = pad_or_truncate(&[10, 20, 30], 5, QWEN3_PAD_TOKEN_ID);
        assert_eq!(real, 3);
        assert_eq!(
            ids,
            vec![10, 20, 30, QWEN3_PAD_TOKEN_ID, QWEN3_PAD_TOKEN_ID]
        );
        assert_eq!(mask, vec![1, 1, 1, 0, 0]);

        let (ids2, mask2, real2) = pad_or_truncate(&[1, 2, 3, 4], 2, 0);
        assert_eq!(real2, 2);
        assert_eq!(ids2, vec![1, 2]);
        assert_eq!(mask2, vec![1, 1]);
    }

    #[cfg(feature = "hf-tokenizer")]
    #[test]
    fn hf_tokenizer_json_roundtrip_and_padding() {
        let mini = r#"{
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
              "<|endoftext|>": 0,
              "<|im_start|>": 1,
              "<|im_end|>": 2,
              "user": 3,
              "assistant": 4,
              "portrait": 5,
              "<unk>": 6
            },
            "unk_token": "<unk>"
          }
        }"#;
        let bridge = TokenizerBridge::from_json_bytes(mini.as_bytes()).expect("load mini tok");
        assert_eq!(bridge.mode(), TokenizerMode::HuggingFace);
        assert_eq!(bridge.pad_token_id(), 0);
        let enc = bridge
            .encode("portrait", PromptTemplate::Flux2KleinQwen3, 16)
            .expect("encode");
        assert_eq!(enc.token_ids.len(), 16);
        assert_eq!(enc.attn_mask.len(), 16);
        assert_eq!(enc.token_ids[0], 1); // <|im_start|>
        assert_eq!(enc.token_ids[1], 3); // user
        assert_eq!(enc.token_ids[2], 5); // portrait
        assert_eq!(enc.token_ids[3], 2); // <|im_end|>
        assert!(enc.real_tokens > 4 && enc.real_tokens < 16);
        assert_eq!(enc.attn_mask[enc.real_tokens - 1], 1);
        assert_eq!(enc.attn_mask[enc.real_tokens], 0);
        assert_eq!(enc.token_ids[15], 0);
    }
}
