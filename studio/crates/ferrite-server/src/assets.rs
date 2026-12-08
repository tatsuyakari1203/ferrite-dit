//! Content-addressed asset store: SHA-256 hex keys, atomic writes, bounded LRU eviction.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Errors surfaced by [`AssetStore`].
#[derive(Debug, thiserror::Error)]
pub enum AssetError {
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid sha256: {0}")]
    InvalidSha256(String),
    #[error("asset not found: {0}")]
    NotFound(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Metadata sidecar for a stored asset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetMeta {
    pub sha256: String,
    pub content_type: String,
    pub size_bytes: usize,
}

/// Snapshot telemetry for the [`AssetStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetStoreStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
}

struct Entry {
    content_type: String,
    size: usize,
}

struct Index {
    map: HashMap<String, Entry>,
    /// LRU order; back = most recently used/inserted. Mirrors [`ShotStore`] semantics so the
    /// freshly inserted entry is never evicted (oversized-single-entry safety).
    order: VecDeque<String>,
    used_bytes: usize,
}

/// SHA-256 hex content-addressed disk store (`asset_dir/<sha256>.bin` + `.meta` sidecar) with a
/// deterministic bounded-byte LRU policy. The in-memory index is rebuilt from disk on startup.
pub struct AssetStore {
    dir: PathBuf,
    max_bytes: usize,
    inner: Mutex<Index>,
}

/// Exact 64 lowercase ASCII hex chars — zero path traversal possible.
pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        // `write!` to a `String` never fails; ignore the infallible result explicitly.
        let _ = write!(out, "{b:02x}");
    }
    out
}

impl AssetStore {
    /// Open (or create) the store at `dir`, rebuilding the index from existing `*.bin` files.
    pub fn new(dir: PathBuf, max_bytes: usize) -> Result<Self, AssetError> {
        fs::create_dir_all(&dir)?;
        let mut map = HashMap::new();
        let mut order = VecDeque::new();
        let mut used_bytes = 0usize;
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            entries.sort(); // deterministic rebuild order
            for path in entries {
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let Some(sha) = name.strip_suffix(".bin") else {
                    continue;
                };
                if !is_valid_sha256(sha) {
                    continue;
                }
                let size = fs::metadata(&path).map(|m| m.len() as usize).unwrap_or(0);
                let content_type =
                    read_meta(&path).unwrap_or_else(|| "application/octet-stream".to_string());
                map.insert(sha.to_string(), Entry { content_type, size });
                order.push_back(sha.to_string());
                used_bytes += size;
            }
        }
        Ok(Self {
            dir,
            max_bytes,
            inner: Mutex::new(Index {
                map,
                order,
                used_bytes,
            }),
        })
    }

    fn bin_path(&self, sha: &str) -> PathBuf {
        self.dir.join(format!("{sha}.bin"))
    }

    fn meta_path(&self, sha: &str) -> PathBuf {
        self.dir.join(format!("{sha}.meta"))
    }

    /// Store `bytes` under its SHA-256 hex key; returns metadata after LRU eviction.
    pub fn put(&self, bytes: &[u8], content_type: &str) -> Result<AssetMeta, AssetError> {
        let sha = sha256_hex(bytes);
        let tmp = self.dir.join(format!("{sha}.tmp.{}", uuid::Uuid::new_v4()));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, self.bin_path(&sha))?;
        write_meta(&self.meta_path(&sha), content_type)?;

        let mut idx = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = idx.map.remove(&sha) {
            idx.used_bytes = idx.used_bytes.saturating_sub(prev.size);
            if let Some(pos) = idx.order.iter().position(|o| o == &sha) {
                idx.order.remove(pos);
            }
        }
        idx.map.insert(
            sha.clone(),
            Entry {
                content_type: content_type.to_string(),
                size: bytes.len(),
            },
        );
        idx.order.push_back(sha.clone());
        idx.used_bytes += bytes.len();
        while idx.used_bytes > self.max_bytes && idx.order.len() > 1 {
            if let Some(oldest) = idx.order.pop_front()
                && let Some(e) = idx.map.remove(&oldest)
            {
                idx.used_bytes = idx.used_bytes.saturating_sub(e.size);
                let _ = fs::remove_file(self.bin_path(&oldest));
                let _ = fs::remove_file(self.meta_path(&oldest));
            }
        }
        Ok(AssetMeta {
            sha256: sha,
            content_type: content_type.to_string(),
            size_bytes: bytes.len(),
        })
    }

    /// Fetch bytes + content type with an LRU touch.
    pub fn get(&self, sha: &str) -> Option<(Vec<u8>, String)> {
        if !is_valid_sha256(sha) {
            return None;
        }
        let content_type = {
            let mut idx = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !idx.map.contains_key(sha) {
                return None;
            }
            if let Some(pos) = idx.order.iter().position(|o| o == sha) {
                idx.order.remove(pos);
                idx.order.push_back(sha.to_string());
            }
            idx.map.get(sha)?.content_type.clone()
        };
        fs::read(self.bin_path(sha))
            .ok()
            .map(|bytes| (bytes, content_type))
    }

    /// Disk path of a stored asset (index-backed only).
    pub fn path_of(&self, sha: &str) -> Option<PathBuf> {
        if !is_valid_sha256(sha) {
            return None;
        }
        let idx = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        idx.map.contains_key(sha).then(|| self.bin_path(sha))
    }

    /// Remove an asset from disk + index.
    pub fn delete(&self, sha: &str) -> bool {
        if !is_valid_sha256(sha) {
            return false;
        }
        let mut idx = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(e) = idx.map.remove(sha) else {
            return false;
        };
        idx.used_bytes = idx.used_bytes.saturating_sub(e.size);
        if let Some(pos) = idx.order.iter().position(|o| o == sha) {
            idx.order.remove(pos);
        }
        drop(idx);
        let _ = fs::remove_file(self.bin_path(sha));
        let _ = fs::remove_file(self.meta_path(sha));
        true
    }

    pub fn stats(&self) -> AssetStoreStats {
        let idx = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        AssetStoreStats {
            entries: idx.map.len(),
            used_bytes: idx.used_bytes,
            max_bytes: self.max_bytes,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }
}

fn read_meta(bin_path: &Path) -> Option<String> {
    let meta_path = bin_path.with_extension("meta");
    fs::read_to_string(meta_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn write_meta(meta_path: &Path, content_type: &str) -> Result<(), AssetError> {
    // Atomic `.meta` write: unique tmp + rename so readers never see a torn MIME line.
    let tmp_name = format!(
        "{}.tmp.{}",
        meta_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("meta"),
        uuid::Uuid::new_v4()
    );
    let tmp = meta_path.with_file_name(tmp_name);
    fs::write(&tmp, format!("{content_type}\n"))?;
    fs::rename(&tmp, meta_path)?;
    Ok(())
}
