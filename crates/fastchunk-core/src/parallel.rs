use std::path::{Path, PathBuf};

use memchr::memchr;
use rayon::prelude::*;

use crate::io::{load_file, ReusableBuffer, MMAP_THRESHOLD};
use crate::merge::merge_spans;
use crate::text::TextSplitter;
use crate::{validate_input_len, ChunkConfig, ChunkError, ChunkIndex, Splitter, TokenSizer};

/// Threshold above which a single buffer is partitioned across Rayon workers.
pub const PARALLEL_SLICE_THRESHOLD: usize = 4 * 1024 * 1024; // 4 MiB

/// Summary result for a single file processed in parallel.
#[derive(Debug)]
pub struct FileChunkResult {
    pub path: PathBuf,
    pub bytes: usize,
    pub chunks: usize,
    pub index: Option<ChunkIndex>,
}

/// Processes many files in parallel using Rayon work-stealing.
///
/// Each worker reuses its `ReusableBuffer` and atomic/merged `ChunkIndex` pair across files,
/// driving steady-state heap allocation near zero. Individual files are never sharded across
/// threads so stateful splitters (e.g., AST or Markdown fences) always see the full file.
pub fn chunk_files_parallel<F>(
    paths: &[PathBuf],
    sizer: &dyn TokenSizer,
    config: &ChunkConfig,
    keep_indices: bool,
    make_splitter: F,
) -> Vec<Result<FileChunkResult, ChunkError>>
where
    F: Fn(&Path) -> Box<dyn Splitter> + Sync,
{
    paths
        .par_iter()
        .map_init(
            || {
                (
                    ReusableBuffer::with_capacity(MMAP_THRESHOLD as usize),
                    ChunkIndex::with_capacity(256),
                    ChunkIndex::with_capacity(64),
                )
            },
            |(buf, raw, merged), path| {
                raw.clear();
                merged.clear();

                let view = load_file(path, buf)?;
                let bytes = view.len();
                validate_input_len(bytes)?;
                let splitter = make_splitter(path);
                splitter.split_into(&view, sizer, raw);
                merge_spans(raw, config, merged);

                let chunks = merged.len();
                Ok(FileChunkResult {
                    path: path.clone(),
                    bytes,
                    chunks,
                    index: if keep_indices {
                        Some(merged.clone())
                    } else {
                        None
                    },
                })
            },
        )
        .collect()
}

/// Splits a large in-memory text/Markdown buffer into fence- and span-safe shards and processes
/// atomic spans in parallel across Rayon threads, then merges once sequentially into `out`.
///
/// Restricted to `&TextSplitter` at compile time so stateful AST splitters are never sharded.
pub fn chunk_large_slice_parallel(
    input: &[u8],
    splitter: &TextSplitter,
    sizer: &dyn TokenSizer,
    config: &ChunkConfig,
    out: &mut ChunkIndex,
) -> Result<(), ChunkError> {
    chunk_slice_parallel_with_threshold(
        input,
        splitter,
        sizer,
        config,
        PARALLEL_SLICE_THRESHOLD,
        rayon::current_num_threads().max(1),
        out,
    )
}

#[doc(hidden)]
pub fn chunk_slice_parallel_with_threshold(
    input: &[u8],
    splitter: &TextSplitter,
    sizer: &dyn TokenSizer,
    config: &ChunkConfig,
    min_parallel_bytes: usize,
    num_shards: usize,
    out: &mut ChunkIndex,
) -> Result<(), ChunkError> {
    out.clear();
    let len = input.len();
    validate_input_len(len)?;
    if len == 0 {
        return Ok(());
    }

    let num_shards = num_shards.max(1);
    if len < min_parallel_bytes || num_shards == 1 {
        let mut raw = ChunkIndex::new();
        splitter.split_atomic(input, sizer, &mut raw);
        merge_spans(&raw, config, out);
        return Ok(());
    }

    let block_size = len.div_ceil(num_shards);
    let mut bounds = Vec::with_capacity(num_shards + 1);
    bounds.push(0usize);

    let mut next_target = block_size;
    let mut cursor = 0usize;
    let mut in_fence: Option<u8> = None;

    while cursor < len && next_target < len {
        let line_end = match memchr(b'\n', &input[cursor..]) {
            Some(rel) => cursor + rel + 1,
            None => len,
        };
        let line = &input[cursor..line_end];
        let line_no_nl = if line.ends_with(b"\n") {
            &line[..line.len() - 1]
        } else {
            line
        };

        let mut is_safe_end = false;
        if let Some(fence_ch) = in_fence {
            if TextSplitter::fence_marker(line_no_nl) == Some(fence_ch) {
                in_fence = None;
                is_safe_end = true;
            }
        } else if splitter.markdown {
            if let Some(fence_ch) = TextSplitter::fence_marker(line_no_nl) {
                in_fence = Some(fence_ch);
            } else if TextSplitter::is_heading(line_no_nl)
                || TextSplitter::is_blank_line(line_no_nl)
            {
                is_safe_end = true;
            }
        } else if TextSplitter::is_blank_line(line_no_nl) {
            is_safe_end = true;
        }

        if is_safe_end && line_end >= next_target && line_end < len {
            bounds.push(line_end);
            next_target = line_end.saturating_add(block_size);
        }

        cursor = line_end;
    }
    bounds.push(len);

    if bounds.len() <= 2 {
        let mut raw = ChunkIndex::new();
        splitter.split_atomic(input, sizer, &mut raw);
        merge_spans(&raw, config, out);
        return Ok(());
    }

    let partials: Vec<(u32, ChunkIndex)> = bounds
        .windows(2)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|w| {
            let start = w[0];
            let end = w[1];
            let mut raw = ChunkIndex::new();
            splitter.split_atomic(&input[start..end], sizer, &mut raw);
            debug_assert!(start <= u32::MAX as usize);
            (start as u32, raw)
        })
        .collect();

    let total_raw: usize = partials.iter().map(|(_, p)| p.len()).sum();
    let mut combined_raw = ChunkIndex::with_capacity(total_raw);
    for (base, part) in partials {
        combined_raw.extend_offset(&part, base);
    }

    merge_spans(&combined_raw, config, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::TextSplitter;

    struct ByteDiv4;
    impl TokenSizer for ByteDiv4 {
        fn count_tokens(&self, slice: &[u8]) -> u16 {
            slice.len().div_ceil(4).min(u16::MAX as usize) as u16
        }
    }

    #[test]
    fn large_slice_parallel_matches_utf8() {
        let unit = "Heading\n\nسلام دنیا This is a test paragraph with multilingual UTF-8 text.\n\n";
        let data = unit.repeat(70_000);
        let bytes = data.as_bytes();
        assert!(bytes.len() > PARALLEL_SLICE_THRESHOLD);

        let cfg = ChunkConfig::default();
        let splitter = TextSplitter::new(true, cfg);
        let mut out = ChunkIndex::new();
        chunk_large_slice_parallel(bytes, &splitter, &ByteDiv4, &cfg, &mut out).unwrap();

        assert!(out.len() > 1);
        for s in out.iter_slices(bytes) {
            assert!(std::str::from_utf8(s).is_ok());
        }
    }
}
