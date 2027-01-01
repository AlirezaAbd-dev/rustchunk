//! Zero-copy, Structure-of-Arrays (SoA) text and Markdown chunking engine.
//!
//! `rustchunk-core` provides:
//! - [`ChunkIndex`]: cache-dense SoA span storage (`starts`, `ends`, `token_lens`, `kinds`)
//! - [`text::TextSplitter`]: zero-regex `memchr`-based Markdown and plain-text splitter
//! - [`merge::merge_spans`]: L1-cache-friendly span packer with overlap and tail merging
//! - [`io`]: hybrid ingestion (buffered `<= 64 KiB`, `mmap` + `madvise` `> 64 KiB`)
//! - [`parallel`]: file-level Rayon parallelism and fence-aware intra-file sharding
//! - [`PreparedSizer`]: optional single-pass prefix-offset token query helper
//!
//! # Example
//!
//! ```
//! use rustchunk_core::{chunk_bytes, text::TextSplitter, ChunkConfig, ChunkIndex, TokenSizer};
//!
//! struct ByteDiv4;
//! impl TokenSizer for ByteDiv4 {
//!     fn count_tokens(&self, slice: &[u8]) -> u16 {
//!         slice.len().div_ceil(4).min(u16::MAX as usize) as u16
//!     }
//! }
//!
//! let cfg = ChunkConfig::default();
//! let splitter = TextSplitter::new(true, cfg);
//! let mut out = ChunkIndex::new();
//! chunk_bytes(b"# Hello\n\nWorld.\n", &splitter, &ByteDiv4, &cfg, &mut out).unwrap();
//! assert!(!out.is_empty());
//! ```

pub mod html;
pub mod io;
pub mod json;
pub mod merge;
pub mod metadata;
pub mod parallel;
pub mod text;

pub use html::HtmlSplitter;
pub use json::JsonSplitter;
pub use metadata::{
    compute_chunk_hashes, diff_chunks, hash_bytes, materialize_chunk_text, ChunkDiff, ChunkMeta,
    SymbolSpan, NO_META,
};

#[non_exhaustive]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChunkKind {
    Plain = 0,
    Heading = 1,
    CodeBlock = 2,
    AstSymbol = 3,
    Table = 4,
    HtmlBlock = 5,
    JsonNode = 6,
}

impl From<u8> for ChunkKind {
    #[inline]
    fn from(v: u8) -> Self {
        match v {
            1 => ChunkKind::Heading,
            2 => ChunkKind::CodeBlock,
            3 => ChunkKind::AstSymbol,
            4 => ChunkKind::Table,
            5 => ChunkKind::HtmlBlock,
            6 => ChunkKind::JsonNode,
            _ => ChunkKind::Plain,
        }
    }
}

/// Structure-of-Arrays (SoA) chunk index for cache-dense merging and zero-copy slicing.
///
/// Storing `token_lens` as contiguous `u16` values packs 32 entries per 64-byte cache line,
/// allowing span merging without ever touching the underlying text buffer.
#[derive(Debug, Default, Clone)]
pub struct ChunkIndex {
    pub starts: Vec<u32>,
    pub ends: Vec<u32>,
    pub token_lens: Vec<u16>,
    pub kinds: Vec<u8>,
}

impl ChunkIndex {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            starts: Vec::with_capacity(cap),
            ends: Vec::with_capacity(cap),
            token_lens: Vec::with_capacity(cap),
            kinds: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.starts.clear();
        self.ends.clear();
        self.token_lens.clear();
        self.kinds.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    #[inline]
    pub fn push(&mut self, start: u32, end: u32, token_len: u16, kind: ChunkKind) {
        self.starts.push(start);
        self.ends.push(end);
        self.token_lens.push(token_len);
        self.kinds.push(kind as u8);
    }

    #[inline]
    pub fn slice<'a>(&self, idx: usize, buf: &'a [u8]) -> &'a [u8] {
        let s = self.starts[idx] as usize;
        let e = self.ends[idx] as usize;
        &buf[s..e]
    }

    #[inline]
    pub fn iter_slices<'a>(&'a self, buf: &'a [u8]) -> impl Iterator<Item = &'a [u8]> + 'a {
        self.starts
            .iter()
            .zip(self.ends.iter())
            .map(move |(&s, &e)| &buf[s as usize..e as usize])
    }

    #[inline]
    pub fn extend_offset(&mut self, other: &ChunkIndex, base_offset: u32) {
        self.starts.reserve(other.len());
        self.ends.reserve(other.len());
        self.token_lens.reserve(other.len());
        self.kinds.reserve(other.len());
        for i in 0..other.len() {
            self.starts.push(other.starts[i] + base_offset);
            self.ends.push(other.ends[i] + base_offset);
            self.token_lens.push(other.token_lens[i]);
            self.kinds.push(other.kinds[i]);
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ChunkConfig {
    pub max_tokens: u16,
    pub overlap_tokens: u16,
    pub min_chunk_tokens: u16,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            overlap_tokens: 0,
            min_chunk_tokens: 32,
        }
    }
}

pub trait TokenSizer: Sync {
    fn count_tokens(&self, slice: &[u8]) -> u16;

    /// Optional single-pass preparation hook returning monotonic exclusive token end byte offsets
    /// for `input`. Returns `None` by default (zero overhead for SIMD/heuristic estimators).
    #[inline]
    fn prepare_prefix_offsets(&self, _input: &[u8]) -> Option<Vec<u32>> {
        None
    }

    /// Optional single-pass preparation hook returning monotonic `(starts, ends)` byte offset
    /// pairs for tokenizers that may strip whitespace or leave gaps between tokens (e.g.,
    /// HuggingFace WordPiece/Whitespace models). Falls back to [`Self::prepare_prefix_offsets`].
    #[inline]
    fn prepare_prefix_spans(&self, _input: &[u8]) -> Option<(Vec<u32>, Vec<u32>)> {
        None
    }
}

/// Prepared per-document token sizer avoiding dynamic dispatch or repeated BPE re-encoding.
pub enum PreparedSizer<'a> {
    Direct(&'a dyn TokenSizer),
    PrefixOffsets(Vec<u32>),
    PrefixSpans(Vec<u32>, Vec<u32>),
}

impl<'a> PreparedSizer<'a> {
    #[inline]
    pub fn new(sizer: &'a dyn TokenSizer, input: &[u8]) -> Self {
        if let Some((starts, ends)) = sizer.prepare_prefix_spans(input) {
            return Self::PrefixSpans(starts, ends);
        }
        match sizer.prepare_prefix_offsets(input) {
            Some(ends) => Self::PrefixOffsets(ends),
            None => Self::Direct(sizer),
        }
    }

    #[inline]
    pub fn count_range(&self, input: &[u8], start: usize, end: usize) -> u16 {
        if start >= end {
            return 0;
        }
        match self {
            Self::Direct(sizer) => sizer.count_tokens(&input[start..end]),
            Self::PrefixOffsets(ends) => {
                if ends.is_empty() {
                    return 0;
                }
                debug_assert!(start <= u32::MAX as usize && end <= u32::MAX as usize);
                let start_u32 = start as u32;
                let end_u32 = end as u32;
                let s = ends.partition_point(|&e| e <= start_u32);
                let e = ends.partition_point(|&e| e <= end_u32);
                let mut count = e.saturating_sub(s);
                if e < ends.len() && (e == 0 || ends[e - 1] < end_u32) {
                    count += 1;
                }
                count.min(u16::MAX as usize) as u16
            }
            Self::PrefixSpans(starts, ends) => {
                if ends.is_empty() {
                    return 0;
                }
                debug_assert!(start <= u32::MAX as usize && end <= u32::MAX as usize);
                let start_u32 = start as u32;
                let end_u32 = end as u32;
                let s = ends.partition_point(|&e| e <= start_u32);
                let e = starts.partition_point(|&st| st < end_u32);
                e.saturating_sub(s).min(u16::MAX as usize) as u16
            }
        }
    }
}

pub trait Splitter: Sync {
    fn split_into(&self, input: &[u8], sizer: &dyn TokenSizer, out: &mut ChunkIndex);

    /// Returns `true` when this splitter already emits merged, budget-respecting chunks
    /// so callers (`chunk_bytes`, `chunk_file`, `chunk_files_parallel`) skip the redundant
    /// `merge_spans` pass.
    #[inline]
    fn emits_merged(&self) -> bool {
        false
    }
}

#[derive(thiserror::Error, Debug)]
pub enum ChunkError {
    #[error("input length {len} exceeds maximum supported u32 offset {max}")]
    InputTooLarge { len: usize, max: usize },
    #[error(transparent)]
    Io(#[from] crate::io::IoError),
}

#[inline]
pub fn validate_input_len(len: usize) -> Result<(), ChunkError> {
    if len > u32::MAX as usize {
        return Err(ChunkError::InputTooLarge {
            len,
            max: u32::MAX as usize,
        });
    }
    Ok(())
}

/// Validates input bounds, splits `input` into atomic spans, and merges them into `out`.
pub fn chunk_bytes(
    input: &[u8],
    splitter: &dyn Splitter,
    sizer: &dyn TokenSizer,
    config: &ChunkConfig,
    out: &mut ChunkIndex,
) -> Result<(), ChunkError> {
    validate_input_len(input.len())?;
    if splitter.emits_merged() {
        out.clear();
        splitter.split_into(input, sizer, out);
    } else {
        let mut raw = ChunkIndex::new();
        splitter.split_into(input, sizer, &mut raw);
        merge::merge_spans(&raw, config, out);
    }
    Ok(())
}

/// Loads `path` into a reusable buffer or mmap, validates input bounds, splits, and merges into `out`.
pub fn chunk_file(
    path: &std::path::Path,
    splitter: &dyn Splitter,
    sizer: &dyn TokenSizer,
    config: &ChunkConfig,
    out: &mut ChunkIndex,
) -> Result<usize, ChunkError> {
    let mut buf = io::ReusableBuffer::with_capacity(io::MMAP_THRESHOLD as usize);
    let view = io::load_file(path, &mut buf)?;
    let len = view.len();
    validate_input_len(len)?;
    if splitter.emits_merged() {
        out.clear();
        splitter.split_into(&view, sizer, out);
    } else {
        let mut raw = ChunkIndex::new();
        splitter.split_into(&view, sizer, &mut raw);
        merge::merge_spans(&raw, config, out);
    }
    Ok(len)
}

/// Walks backward at most 3 bytes to guarantee a valid UTF-8 character boundary.
/// Zero `.chars()` iteration.
#[inline]
pub fn floor_utf8_boundary(bytes: &[u8], mut idx: usize) -> usize {
    if idx >= bytes.len() {
        return bytes.len();
    }
    let mut steps = 0;
    while idx > 0 && steps < 3 && (bytes[idx] & 0xC0) == 0x80 {
        idx -= 1;
        steps += 1;
    }
    idx
}

/// Walks forward at most 3 bytes to guarantee a valid UTF-8 character boundary.
#[inline]
pub fn ceil_utf8_boundary(bytes: &[u8], mut idx: usize) -> usize {
    let len = bytes.len();
    if idx >= len {
        return len;
    }
    let mut steps = 0;
    while idx < len && steps < 3 && (bytes[idx] & 0xC0) == 0x80 {
        idx += 1;
        steps += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_boundary_persian() {
        // Each Persian character is 2 bytes in UTF-8.
        let text = "سلام دنیا";
        let bytes = text.as_bytes();
        // Odd byte indices inside 2-byte chars should snap backward/forward cleanly.
        assert_eq!(floor_utf8_boundary(bytes, 1), 0);
        assert_eq!(ceil_utf8_boundary(bytes, 1), 2);
        assert_eq!(floor_utf8_boundary(bytes, 2), 2);
        assert_eq!(ceil_utf8_boundary(bytes, 2), 2);
        assert_eq!(floor_utf8_boundary(bytes, bytes.len()), bytes.len());
    }

    #[test]
    fn utf8_boundary_4byte_emoji() {
        let text = "🚀ok";
        let bytes = text.as_bytes();
        for i in 1..4 {
            assert_eq!(floor_utf8_boundary(bytes, i), 0);
            assert_eq!(ceil_utf8_boundary(bytes, i), 4);
        }
    }

    #[test]
    fn chunk_index_soa_ops() {
        let buf = b"hello world";
        let mut idx = ChunkIndex::with_capacity(2);
        idx.push(0, 5, 1, ChunkKind::Plain);
        idx.push(6, 11, 1, ChunkKind::Heading);
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.slice(0, buf), b"hello");
        assert_eq!(idx.slice(1, buf), b"world");
        let slices: Vec<&[u8]> = idx.iter_slices(buf).collect();
        assert_eq!(slices, vec![b"hello".as_slice(), b"world".as_slice()]);
        idx.clear();
        assert!(idx.is_empty());
    }

    struct ByteDiv4;
    impl TokenSizer for ByteDiv4 {
        fn count_tokens(&self, slice: &[u8]) -> u16 {
            slice.len().div_ceil(4).min(u16::MAX as usize) as u16
        }
    }

    #[test]
    fn validate_input_len_bounds() {
        assert!(validate_input_len(u32::MAX as usize).is_ok());

        #[cfg(target_pointer_width = "64")]
        {
            let over = (u32::MAX as usize).saturating_add(1);
            let err = validate_input_len(over).unwrap_err();
            assert!(matches!(
                err,
                ChunkError::InputTooLarge { len, max } if len == over && max == u32::MAX as usize
            ));
        }
    }

    #[test]
    fn chunk_bytes_empty_and_non_empty() {
        let cfg = ChunkConfig::default();
        let splitter = text::TextSplitter::new(true, cfg);
        let mut out = ChunkIndex::new();

        chunk_bytes(b"", &splitter, &ByteDiv4, &cfg, &mut out).unwrap();
        assert!(out.is_empty());

        let doc = b"# Title\n\nFirst paragraph.\n\nSecond paragraph.\n";
        chunk_bytes(doc, &splitter, &ByteDiv4, &cfg, &mut out).unwrap();
        assert!(!out.is_empty());
        assert_eq!(out.starts[0], 0);
        assert_eq!(out.ends[out.len() - 1] as usize, doc.len());
    }

    #[test]
    fn chunk_file_empty_small_and_mmap() {
        use std::io::Write;
        use tempfile::NamedTempFile;

        let cfg = ChunkConfig::default();
        let splitter = text::TextSplitter::new(true, cfg);
        let mut out = ChunkIndex::new();

        // Empty file
        let empty = NamedTempFile::new().unwrap();
        let len = chunk_file(empty.path(), &splitter, &ByteDiv4, &cfg, &mut out).unwrap();
        assert_eq!(len, 0);
        assert!(out.is_empty());

        // Small buffered file (< 64 KiB)
        let mut small = NamedTempFile::new().unwrap();
        let small_unit = "# Heading\n\nسلام دنیا Small buffered paragraph.\n\n";
        let small_payload = small_unit.repeat(64);
        assert!(small_payload.len() < io::MMAP_THRESHOLD as usize);
        small.write_all(small_payload.as_bytes()).unwrap();
        small.flush().unwrap();

        let len = chunk_file(small.path(), &splitter, &ByteDiv4, &cfg, &mut out).unwrap();
        assert_eq!(len, small_payload.len());
        assert!(!out.is_empty());
        for slice in out.iter_slices(small_payload.as_bytes()) {
            assert!(std::str::from_utf8(slice).is_ok());
        }

        // Large memory-mapped file (> 64 KiB)
        let mut large = NamedTempFile::new().unwrap();
        let large_unit = "# Section\n\nMemory-mapped file content with UTF-8 فارسی.\n\n";
        let large_payload = large_unit.repeat(2_000);
        assert!(large_payload.len() > io::MMAP_THRESHOLD as usize);
        large.write_all(large_payload.as_bytes()).unwrap();
        large.flush().unwrap();

        let len = chunk_file(large.path(), &splitter, &ByteDiv4, &cfg, &mut out).unwrap();
        assert_eq!(len, large_payload.len());
        assert!(!out.is_empty());
        for slice in out.iter_slices(large_payload.as_bytes()) {
            assert!(std::str::from_utf8(slice).is_ok());
        }
    }
}
