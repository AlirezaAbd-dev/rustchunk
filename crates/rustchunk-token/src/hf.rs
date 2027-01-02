//! Universal HuggingFace `tokenizer.json` sizing backend (behind `hf-tokenizer`).
//!
//! Disables any baked-in truncation or padding on load so embedding-model tokenizers
//! (e.g. `max_length: 512`) never silently truncate long documents.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use rustchunk_core::TokenSizer;
use tokenizers::Tokenizer;

const MAX_CACHE_ENTRIES: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileCacheKey {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BytesCacheKey {
    hash: u64,
    len: usize,
}

static FILE_CACHE: OnceLock<Mutex<Vec<(FileCacheKey, HfTokenizerSizer)>>> = OnceLock::new();
static BYTES_CACHE: OnceLock<Mutex<Vec<(BytesCacheKey, HfTokenizerSizer)>>> = OnceLock::new();

/// Exact token counter backed by any HuggingFace `tokenizer.json` model (BPE, WordPiece,
/// Unigram, etc.).
///
/// Cloning is cheap (`Arc<Tokenizer>`), and all methods are `Send + Sync`.
#[derive(Clone)]
pub struct HfTokenizerSizer {
    tokenizer: Arc<Tokenizer>,
    #[cfg(test)]
    encode_calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl HfTokenizerSizer {
    /// Returns a cheap pointer-equality check useful for verifying cache hits.
    #[inline]
    pub fn shares_backing(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.tokenizer, &other.tokenizer)
    }

    #[cfg(test)]
    pub(crate) fn encode_calls(&self) -> usize {
        self.encode_calls.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn reset_encode_calls(&self) {
        self.encode_calls
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn sanitize(mut tok: Tokenizer) -> Result<Self, String> {
        tok.with_truncation(None).map_err(|e| e.to_string())?;
        tok.with_padding(None);
        Ok(Self {
            tokenizer: Arc::new(tok),
            #[cfg(test)]
            encode_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })
    }

    /// Loads a `tokenizer.json` file from disk, stripping any truncation/padding configuration.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        Tokenizer::from_file(path)
            .map_err(|e| e.to_string())
            .and_then(Self::sanitize)
    }

    /// Loads a `tokenizer.json` payload from raw bytes, stripping any truncation/padding
    /// configuration.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Tokenizer::from_bytes(bytes)
            .map_err(|e| e.to_string())
            .and_then(Self::sanitize)
    }
}

impl TokenSizer for HfTokenizerSizer {
    #[inline]
    fn count_tokens(&self, slice: &[u8]) -> u16 {
        if slice.is_empty() {
            return 0;
        }
        let text: Cow<'_, str> = match std::str::from_utf8(slice) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(slice),
        };
        #[cfg(test)]
        self.encode_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match self.tokenizer.encode(text.as_ref(), false) {
            Ok(enc) => enc.len().min(u16::MAX as usize) as u16,
            Err(_) => 0,
        }
    }

    fn prepare_prefix_spans(&self, input: &[u8]) -> Option<(Vec<u32>, Vec<u32>)> {
        if input.is_empty() {
            return Some((Vec::new(), Vec::new()));
        }
        if input.len() > u32::MAX as usize {
            return None;
        }
        let text = std::str::from_utf8(input).ok()?;
        #[cfg(test)]
        self.encode_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let enc = self.tokenizer.encode(text, false).ok()?;
        let offsets = enc.get_offsets();
        let mut starts = Vec::with_capacity(offsets.len());
        let mut ends = Vec::with_capacity(offsets.len());
        let mut prev_start: u32 = 0;
        let mut prev_end: u32 = 0;
        let max_len = input.len();
        for &(start, end) in offsets {
            let clamped_start = (start.min(max_len) as u32).max(prev_start);
            let clamped_end = (end.min(max_len) as u32).max(prev_end).max(clamped_start);
            prev_start = clamped_start;
            prev_end = clamped_end;
            starts.push(clamped_start);
            ends.push(clamped_end);
        }
        Some((starts, ends))
    }
}

/// Loads a HuggingFace `tokenizer.json` file through a bounded 16-entry thread-safe cache
/// keyed by `(canonical_path, len, mtime)`.
pub fn load_cached_hf_tokenizer_file(path: impl AsRef<Path>) -> Result<HfTokenizerSizer, String> {
    let p = path.as_ref();
    let meta = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let canonical = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let key = FileCacheKey {
        path: canonical,
        len: meta.len(),
        modified: meta.modified().ok(),
    };

    let cache = FILE_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            let entry = guard.remove(pos);
            let sizer = entry.1.clone();
            guard.push(entry);
            return Ok(sizer);
        }
    }

    let sizer = HfTokenizerSizer::from_file(p)?;

    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            let entry = guard.remove(pos);
            let existing = entry.1.clone();
            guard.push(entry);
            return Ok(existing);
        }
        if guard.len() >= MAX_CACHE_ENTRIES {
            guard.remove(0);
        }
        guard.push((key, sizer.clone()));
    }

    Ok(sizer)
}

/// Loads HuggingFace `tokenizer.json` bytes through a bounded 16-entry thread-safe cache
/// keyed by `(xxh3_64(bytes), bytes.len())`.
pub fn load_cached_hf_tokenizer_bytes(bytes: &[u8]) -> Result<HfTokenizerSizer, String> {
    let key = BytesCacheKey {
        hash: rustchunk_core::hash_bytes(bytes),
        len: bytes.len(),
    };

    let cache = BYTES_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            let entry = guard.remove(pos);
            let sizer = entry.1.clone();
            guard.push(entry);
            return Ok(sizer);
        }
    }

    let sizer = HfTokenizerSizer::from_bytes(bytes)?;

    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            let entry = guard.remove(pos);
            let existing = entry.1.clone();
            guard.push(entry);
            return Ok(existing);
        }
        if guard.len() >= MAX_CACHE_ENTRIES {
            guard.remove(0);
        }
        guard.push((key, sizer.clone()));
    }

    Ok(sizer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustchunk_core::parallel::chunk_slice_parallel_with_threshold;
    use rustchunk_core::text::TextSplitter;
    use rustchunk_core::{ChunkConfig, ChunkIndex, HtmlSplitter, JsonSplitter, PreparedSizer};

    /// Minimal self-contained offline WordPiece `tokenizer.json` with aggressive
    /// baked-in truncation (`max_length: 8`) and fixed padding (`Fixed: 16`).
    const WORDPIECE_WITH_TRUNC_AND_PAD: &str = r###"{
  "version": "1.0",
  "truncation": {
    "max_length": 8,
    "strategy": "LongestFirst",
    "stride": 0,
    "direction": "Right"
  },
  "padding": {
    "strategy": { "Fixed": 16 },
    "direction": "Right",
    "pad_to_multiple_of": null,
    "pad_id": 0,
    "pad_type_id": 0,
    "pad_token": "[PAD]"
  },
  "added_tokens": [
    { "id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    { "id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
  ],
  "normalizer": { "type": "Lowercase" },
  "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "[UNK]": 1,
      "hello": 2,
      "world": 3,
      "rust": 4,
      "chunk": 5,
      "fast": 6,
      "zero": 7,
      "copy": 8,
      "text": 9,
      "data": 10
    }
  }
}"###;

    /// Minimal self-contained offline ByteLevel BPE `tokenizer.json` supporting English
    /// and arbitrary multibyte UTF-8 (including Persian).
    const BYTE_LEVEL_BPE: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "ByteLevel",
    "add_prefix_space": false,
    "trim_offsets": true,
    "use_regex": true
  },
  "post_processor": null,
  "decoder": {
    "type": "ByteLevel",
    "add_prefix_space": false,
    "trim_offsets": true,
    "use_regex": true
  },
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": true,
    "vocab": {
      "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7, "i": 8, "j": 9,
      "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15, "q": 16, "r": 17, "s": 18, "t": 19,
      "u": 20, "v": 21, "w": 22, "x": 23, "y": 24, "z": 25, "Ġ": 26, ".": 27, ",": 28,
      "he": 29, "ll": 30, "hell": 31, "hello": 32, "wo": 33, "wor": 34, "worl": 35, "world": 36,
      "ru": 37, "rus": 38, "rust": 39, "ch": 40, "chu": 41, "chun": 42, "chunk": 43
    },
    "merges": [
      "h e",
      "l l",
      "he ll",
      "hell o",
      "w o",
      "wo r",
      "wor l",
      "worl d",
      "r u",
      "ru s",
      "rus t",
      "c h",
      "ch u",
      "chu n",
      "chun k"
    ]
  }
}"#;

    #[test]
    fn wordpiece_strips_truncation_and_padding() {
        let sizer = HfTokenizerSizer::from_bytes(WORDPIECE_WITH_TRUNC_AND_PAD.as_bytes()).unwrap();
        assert_eq!(sizer.count_tokens(b""), 0);
        // Would be padded to 16 if padding weren't stripped.
        assert_eq!(sizer.count_tokens(b"hello world"), 2);
        // Would be truncated to 8 if truncation weren't stripped.
        let long = "hello world rust chunk fast zero copy text data ".repeat(15);
        let count = sizer.count_tokens(long.as_bytes());
        assert!(count > 100, "expected >100 tokens, got {count}");
    }

    #[test]
    fn bpe_and_prepared_sizer_parity_and_multibyte() {
        let sizer = HfTokenizerSizer::from_bytes(BYTE_LEVEL_BPE.as_bytes()).unwrap();
        let sample = "hello world rust chunk سلام دنیا.";
        let bytes = sample.as_bytes();
        let direct = sizer.count_tokens(bytes);
        assert!(direct >= 4);

        let prepared = PreparedSizer::new(&sizer, bytes);
        assert_eq!(prepared.count_range(bytes, 0, bytes.len()), direct);
        assert_eq!(prepared.count_range(bytes, 5, 5), 0);
        // Invalid UTF-8 fallback must not panic or return 0.
        assert!(sizer.count_tokens(b"hello \xff\xfe world") >= 2);
    }

    #[test]
    fn works_with_all_splitters_and_parallel_parity() {
        let sizer = HfTokenizerSizer::from_bytes(WORDPIECE_WITH_TRUNC_AND_PAD.as_bytes()).unwrap();
        let cfg = ChunkConfig {
            max_tokens: 10,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };

        let md = "# Title\n\nhello world rust chunk fast zero copy text data\n\nhello world rust chunk fast zero copy text data\n";
        let sp = TextSplitter::new(true, cfg);
        let mut seq = ChunkIndex::new();
        let mut par = ChunkIndex::new();
        rustchunk_core::chunk_bytes(md.as_bytes(), &sp, &sizer, &cfg, &mut seq).unwrap();
        chunk_slice_parallel_with_threshold(md.as_bytes(), &sp, &sizer, &cfg, 16, 4, &mut par)
            .unwrap();
        assert_eq!(par.starts, seq.starts);
        assert_eq!(par.ends, seq.ends);
        assert_eq!(par.token_lens, seq.token_lens);
        assert_eq!(par.kinds, seq.kinds);

        let html = b"<article><h1>hello</h1><p>world rust chunk fast</p></article>";
        let h_idx = HtmlSplitter::new(cfg).split(html, &sizer).unwrap();
        assert!(!h_idx.is_empty());

        let json = br#"{"a":"hello world","b":"rust chunk fast zero copy"}"#;
        let j_idx = JsonSplitter::new(cfg).split(json, &sizer).unwrap();
        assert!(!j_idx.is_empty());
    }

    #[test]
    fn cache_reuses_file_and_bytes_instances() {
        let b1 = load_cached_hf_tokenizer_bytes(WORDPIECE_WITH_TRUNC_AND_PAD.as_bytes()).unwrap();
        let b2 = load_cached_hf_tokenizer_bytes(WORDPIECE_WITH_TRUNC_AND_PAD.as_bytes()).unwrap();
        assert!(b1.shares_backing(&b2));

        let path =
            std::env::temp_dir().join(format!("rustchunk_hf_cache_{}.json", std::process::id()));
        std::fs::write(&path, WORDPIECE_WITH_TRUNC_AND_PAD).unwrap();
        let f1 = load_cached_hf_tokenizer_file(&path).unwrap();
        let f2 = load_cached_hf_tokenizer_file(&path).unwrap();
        assert!(f1.shares_backing(&f2));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn single_encode_for_text_split_and_metadata() {
        let sizer = HfTokenizerSizer::from_bytes(WORDPIECE_WITH_TRUNC_AND_PAD.as_bytes()).unwrap();
        let cfg = ChunkConfig {
            max_tokens: 12,
            overlap_tokens: 3,
            min_chunk_tokens: 2,
        };
        let md = concat!(
            "# Heading\n\n",
            "hello world rust chunk fast zero copy text data hello world rust chunk fast zero copy text data\n\n",
            "| col1 | col2 |\n| --- | --- |\n| hello world | rust chunk |\n| fast zero | copy text |\n\n",
            "```rust\nhello world rust chunk fast zero copy text data\n```\n"
        );
        let bytes = md.as_bytes();
        let splitter = TextSplitter::new(true, cfg);

        sizer.reset_encode_calls();
        let mut out = ChunkIndex::new();
        rustchunk_core::chunk_bytes(bytes, &splitter, &sizer, &cfg, &mut out).unwrap();
        assert!(!out.is_empty());
        assert_eq!(
            sizer.encode_calls(),
            1,
            "chunk_bytes with TextSplitter must call tokenizer.encode exactly once"
        );

        sizer.reset_encode_calls();
        let (idx, _meta) = splitter.split_with_metadata(bytes, &sizer).unwrap();
        assert!(!idx.is_empty());
        assert_eq!(
            sizer.encode_calls(),
            1,
            "split_with_metadata with TextSplitter must call tokenizer.encode exactly once"
        );
    }
}
