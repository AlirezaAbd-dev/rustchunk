use crate::{ChunkConfig, ChunkIndex, ChunkKind};

/// Merges contiguous atomic spans into chunks up to `config.max_tokens`.
///
/// The hot loop only reads `src.token_lens` (`&[u16]`) without touching the input text buffer.
pub fn merge_spans(src: &ChunkIndex, config: &ChunkConfig, out: &mut ChunkIndex) {
    out.clear();
    let n = src.len();
    if n == 0 {
        return;
    }

    let max_tok = config.max_tokens.max(1) as u32;
    let overlap_tok = config
        .overlap_tokens
        .min(config.max_tokens.saturating_sub(1)) as u32;
    let min_tok = config.min_chunk_tokens as u32;

    let lens = &src.token_lens;
    let starts = &src.starts;
    let ends = &src.ends;
    let kinds = &src.kinds;

    let mut prev_span_end = 0usize;
    let mut last_span_end = 0usize;

    let table_kind = ChunkKind::Table as u8;
    let mut i = 0usize;
    while i < n {
        let mut sum = lens[i] as u32;
        let mut j = i + 1;
        if kinds[i] != table_kind {
            while j < n && kinds[j] != table_kind && sum + (lens[j] as u32) <= max_tok {
                sum += lens[j] as u32;
                j += 1;
            }
        }

        let chunk_start = starts[i];
        let chunk_end = ends[j - 1];
        let chunk_tok = sum.min(u16::MAX as u32) as u16;
        let chunk_kind = ChunkKind::from(kinds[i]);
        out.push(chunk_start, chunk_end, chunk_tok, chunk_kind);

        prev_span_end = last_span_end;
        last_span_end = j;

        if j >= n {
            break;
        }

        if overlap_tok == 0 || kinds[i] == table_kind {
            i = j;
        } else {
            // Walk backward from j over token_lens to include up to `overlap_tok` tokens.
            let mut next_i = j;
            let mut ov = 0u32;
            while next_i > i + 1 {
                let t = lens[next_i - 1] as u32;
                if ov + t > overlap_tok {
                    break;
                }
                ov += t;
                next_i -= 1;
            }
            // Guarantee forward progress.
            i = next_i.max(i + 1);
        }
    }

    // Merge a tiny trailing chunk into the previous chunk if within budget,
    // excluding overlap spans already counted in the previous chunk.
    if min_tok > 0 && out.len() >= 2 {
        let last = out.len() - 1;
        if out.kinds[last] != table_kind && out.kinds[last - 1] != table_kind {
            let last_tok = out.token_lens[last] as u32;
            let prev_tok = out.token_lens[last - 1] as u32;
            let unique_tail_tokens: u32 = lens[prev_span_end..last_span_end]
                .iter()
                .map(|&t| t as u32)
                .sum();
            if last_tok < min_tok && prev_tok + unique_tail_tokens <= max_tok {
                out.ends[last - 1] = out.ends[last];
                out.token_lens[last - 1] =
                    (prev_tok + unique_tail_tokens).min(u16::MAX as u32) as u16;
                out.starts.pop();
                out.ends.pop();
                out.token_lens.pop();
                out.kinds.pop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_respects_max_tokens() {
        let mut src = ChunkIndex::new();
        for i in 0..6u32 {
            src.push(i * 10, i * 10 + 10, 100, ChunkKind::Plain);
        }
        let cfg = ChunkConfig {
            max_tokens: 250,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let mut out = ChunkIndex::new();
        merge_spans(&src, &cfg, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(out.token_lens, vec![200, 200, 200]);
        assert_eq!(out.starts, vec![0, 20, 40]);
        assert_eq!(out.ends, vec![20, 40, 60]);
    }

    #[test]
    fn merge_with_overlap_always_progresses() {
        let mut src = ChunkIndex::new();
        for i in 0..5u32 {
            src.push(i * 10, i * 10 + 10, 100, ChunkKind::Plain);
        }
        let cfg = ChunkConfig {
            max_tokens: 250,
            overlap_tokens: 100,
            min_chunk_tokens: 0,
        };
        let mut out = ChunkIndex::new();
        merge_spans(&src, &cfg, &mut out);
        assert!(out.len() >= 3);
        // Second chunk should start at span 1 (byte 10) due to 100-token overlap.
        assert_eq!(out.starts[1], 10);
    }

    #[test]
    fn merge_tiny_tail() {
        let mut src = ChunkIndex::new();
        src.push(0, 10, 100, ChunkKind::Plain);
        src.push(10, 20, 10, ChunkKind::Plain);
        let cfg = ChunkConfig {
            max_tokens: 150,
            overlap_tokens: 0,
            min_chunk_tokens: 32,
        };
        let mut out = ChunkIndex::new();
        merge_spans(&src, &cfg, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out.ends[0], 20);
        assert_eq!(out.token_lens[0], 110);
    }

    #[test]
    fn merge_tail_with_overlap_does_not_double_count() {
        // Spans: [40, 50, 10] with max_tokens=100, overlap=50, min_chunk_tokens=70.
        // Chunk 0: spans 0..2 -> tokens = 40 + 50 = 90.
        // Overlap walks back to span 1 (50 tokens).
        // Chunk 1: spans 1..3 -> tokens = 50 + 10 = 60 (< min_chunk_tokens=70).
        // Unique tail beyond chunk 0 is only span 2 (10 tokens).
        // 90 + 10 = 100 <= max_tokens (whereas naive 90 + 60 = 150 would refuse to merge).
        let mut src = ChunkIndex::new();
        src.push(0, 10, 40, ChunkKind::Plain);
        src.push(10, 20, 50, ChunkKind::Plain);
        src.push(20, 30, 10, ChunkKind::Plain);
        let cfg = ChunkConfig {
            max_tokens: 100,
            overlap_tokens: 50,
            min_chunk_tokens: 70,
        };
        let mut out = ChunkIndex::new();
        merge_spans(&src, &cfg, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out.starts[0], 0);
        assert_eq!(out.ends[0], 30);
        assert_eq!(out.token_lens[0], 100);
        assert!(out.token_lens[0] <= cfg.max_tokens);
    }

    #[test]
    fn merge_tail_with_overlap_respects_max_tokens() {
        // Spans: [40, 50, 15] with max_tokens=100, overlap=50, min_chunk_tokens=70.
        // Chunk 0: spans 0..2 -> 90 tokens.
        // Chunk 1: spans 1..3 -> 65 tokens (< 70).
        // Unique tail = 15 tokens; 90 + 15 = 105 > max_tokens=100, so must NOT merge.
        let mut src = ChunkIndex::new();
        src.push(0, 10, 40, ChunkKind::Plain);
        src.push(10, 20, 50, ChunkKind::Plain);
        src.push(20, 30, 15, ChunkKind::Plain);
        let cfg = ChunkConfig {
            max_tokens: 100,
            overlap_tokens: 50,
            min_chunk_tokens: 70,
        };
        let mut out = ChunkIndex::new();
        merge_spans(&src, &cfg, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out.token_lens, vec![90, 65]);
        assert!(out.token_lens.iter().all(|&t| t <= cfg.max_tokens));
    }
}
