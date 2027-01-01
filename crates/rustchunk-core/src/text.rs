use memchr::memchr;

use crate::metadata::{
    compute_chunk_hashes, compute_line_numbers, compute_markdown_headings,
    compute_markdown_table_headers, ChunkMeta,
};
use crate::{
    chunk_bytes, floor_utf8_boundary, ChunkConfig, ChunkError, ChunkIndex, ChunkKind,
    PreparedSizer, Splitter, TokenSizer,
};

/// Zero-regex Markdown / Plain-Text splitter using SIMD `memchr` newline scanning.
pub struct TextSplitter {
    pub markdown: bool,
    pub config: ChunkConfig,
}

impl TextSplitter {
    #[inline]
    pub fn new(markdown: bool, config: ChunkConfig) -> Self {
        Self { markdown, config }
    }

    #[inline]
    pub(crate) fn is_blank_line(line: &[u8]) -> bool {
        line.iter().all(|&b| b == b' ' || b == b'\t' || b == b'\r')
    }

    #[inline]
    pub(crate) fn fence_marker(line: &[u8]) -> Option<u8> {
        let trimmed = trim_leading_ws(line);
        if trimmed.len() >= 3 {
            let b = trimmed[0];
            if (b == b'`' || b == b'~') && trimmed[1] == b && trimmed[2] == b {
                return Some(b);
            }
        }
        None
    }

    #[inline]
    pub(crate) fn is_heading(line: &[u8]) -> bool {
        let trimmed = trim_leading_ws(line);
        let mut hashes = 0;
        while hashes < trimmed.len() && hashes < 7 && trimmed[hashes] == b'#' {
            hashes += 1;
        }
        (1..=6).contains(&hashes)
            && hashes < trimmed.len()
            && (trimmed[hashes] == b' ' || trimmed[hashes] == b'\t')
    }

    #[inline]
    pub(crate) fn next_line_bounds(input: &[u8], pos: usize) -> (usize, &[u8]) {
        let len = input.len();
        let line_end = match memchr(b'\n', &input[pos..]) {
            Some(rel) => pos + rel + 1,
            None => len,
        };
        let line = &input[pos..line_end];
        let line_no_nl = if line.ends_with(b"\n") {
            &line[..line.len() - 1]
        } else {
            line
        };
        (line_end, line_no_nl)
    }

    #[inline]
    pub(crate) fn is_table_row(line_no_nl: &[u8]) -> bool {
        !Self::is_blank_line(line_no_nl)
            && Self::fence_marker(line_no_nl).is_none()
            && !Self::is_heading(line_no_nl)
            && memchr(b'|', line_no_nl).is_some()
    }

    /// Returns `true` if `line_no_nl` is a valid GFM pipe-table delimiter row
    /// (`|?[\s:-]+(\|[\s:-]+)+|?` with at least one `-` in every cell).
    pub(crate) fn is_gfm_table_delimiter(line_no_nl: &[u8]) -> bool {
        let mut s = line_no_nl;
        while let Some(&b) = s.first() {
            if b == b' ' || b == b'\t' || b == b'\r' {
                s = &s[1..];
            } else {
                break;
            }
        }
        while let Some(&b) = s.last() {
            if b == b' ' || b == b'\t' || b == b'\r' {
                s = &s[..s.len() - 1];
            } else {
                break;
            }
        }
        if s.is_empty() || memchr(b'|', s).is_none() || memchr(b'-', s).is_none() {
            return false;
        }
        if !s
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b':' | b'-' | b'|'))
        {
            return false;
        }
        let has_outer_pipe = s.first() == Some(&b'|') || s.last() == Some(&b'|');
        if let Some(rest) = s.strip_prefix(b"|") {
            s = rest;
        }
        if let Some(rest) = s.strip_suffix(b"|") {
            s = rest;
        }
        let mut cell_count = 0usize;
        for mut cell in s.split(|&b| b == b'|') {
            while let Some(&b) = cell.first() {
                if b == b' ' || b == b'\t' {
                    cell = &cell[1..];
                } else {
                    break;
                }
            }
            while let Some(&b) = cell.last() {
                if b == b' ' || b == b'\t' {
                    cell = &cell[..cell.len() - 1];
                } else {
                    break;
                }
            }
            if let Some(rest) = cell.strip_prefix(b":") {
                cell = rest;
            }
            if let Some(rest) = cell.strip_suffix(b":") {
                cell = rest;
            }
            if cell.is_empty() || !cell.iter().all(|&b| b == b'-') {
                return false;
            }
            cell_count += 1;
        }
        cell_count >= if has_outer_pipe { 1 } else { 2 }
    }

    /// Splits `input` into atomic spans, delegating directly to `Splitter::split_into`.
    #[inline]
    pub fn split_atomic(&self, input: &[u8], sizer: &dyn TokenSizer, out: &mut ChunkIndex) {
        self.split_into(input, sizer, out);
    }

    /// Splits `input` and computes opt-in [`ChunkMeta`] (line numbers and, for Markdown,
    /// fence-aware heading breadcrumbs) without touching the default fast path.
    pub fn split_with_metadata(
        &self,
        input: &[u8],
        sizer: &dyn TokenSizer,
    ) -> Result<(ChunkIndex, ChunkMeta), ChunkError> {
        let mut out = ChunkIndex::new();
        chunk_bytes(input, self, sizer, &self.config, &mut out)?;
        let mut meta = ChunkMeta::new();
        compute_line_numbers(input, &out, &mut meta);
        if self.markdown {
            compute_markdown_headings(input, &out, &mut meta);
            compute_markdown_table_headers(input, &out, &mut meta);
        }
        meta.hashes = compute_chunk_hashes(input, &out);
        Ok((out, meta))
    }

    fn push_span(
        &self,
        input: &[u8],
        start: usize,
        end: usize,
        kind: ChunkKind,
        prepared: &PreparedSizer<'_>,
        out: &mut ChunkIndex,
    ) {
        if start >= end {
            return;
        }
        let max_tok = self.config.max_tokens.max(1);
        let tokens = prepared.count_range(input, start, end);
        if tokens <= max_tok {
            debug_assert!(start <= u32::MAX as usize && end <= u32::MAX as usize);
            out.push(start as u32, end as u32, tokens, kind);
            return;
        }

        // Oversized atomic span: split on '\n', then ASCII space, then UTF-8 boundary.
        split_oversized_with_budget(
            input,
            start,
            end,
            self.config.max_tokens.max(1),
            kind,
            prepared,
            out,
        );
    }

    fn emit_table_spans(
        &self,
        input: &[u8],
        table_start: usize,
        header_end: usize,
        rows: &[(usize, usize)],
        prepared: &PreparedSizer<'_>,
        out: &mut ChunkIndex,
    ) {
        let max_tok = self.config.max_tokens.max(1);
        let table_end = rows.last().map_or(header_end, |&(_, e)| e);
        let total_tokens = prepared.count_range(input, table_start, table_end);
        if total_tokens <= max_tok {
            debug_assert!(table_start <= u32::MAX as usize && table_end <= u32::MAX as usize);
            out.push(
                table_start as u32,
                table_end as u32,
                total_tokens,
                ChunkKind::Table,
            );
            return;
        }

        let header_tokens = prepared.count_range(input, table_start, header_end);
        let mut row_idx = 0usize;

        // Chunk 0: header + delimiter + as many complete body rows as fit in `max_tok`.
        if header_tokens > max_tok {
            split_oversized_with_budget(
                input,
                table_start,
                header_end,
                max_tok,
                ChunkKind::Table,
                prepared,
                out,
            );
        } else {
            let mut chunk0_end = header_end;
            let mut chunk0_tok = header_tokens;
            while row_idx < rows.len() {
                let (_, r_end) = rows[row_idx];
                let candidate_tok = prepared.count_range(input, table_start, r_end);
                if candidate_tok <= max_tok {
                    chunk0_end = r_end;
                    chunk0_tok = candidate_tok;
                    row_idx += 1;
                } else {
                    break;
                }
            }
            debug_assert!(table_start <= u32::MAX as usize && chunk0_end <= u32::MAX as usize);
            out.push(
                table_start as u32,
                chunk0_end as u32,
                chunk0_tok,
                ChunkKind::Table,
            );
        }

        // Continuation chunks reserve space for the repeated table header.
        let effective_max = max_tok.saturating_sub(header_tokens).max(1);
        while row_idx < rows.len() {
            let (batch_start, first_end) = rows[row_idx];
            let first_tok = prepared.count_range(input, batch_start, first_end);
            if first_tok > effective_max {
                // Single row exceeds remaining budget: fall back to oversized splitting.
                split_oversized_with_budget(
                    input,
                    batch_start,
                    first_end,
                    effective_max,
                    ChunkKind::Table,
                    prepared,
                    out,
                );
                row_idx += 1;
                continue;
            }

            let mut batch_end = first_end;
            let mut batch_tok = first_tok;
            row_idx += 1;
            while row_idx < rows.len() {
                let (_, r_end) = rows[row_idx];
                let candidate_tok = prepared.count_range(input, batch_start, r_end);
                if candidate_tok <= effective_max {
                    batch_end = r_end;
                    batch_tok = candidate_tok;
                    row_idx += 1;
                } else {
                    break;
                }
            }
            debug_assert!(batch_start <= u32::MAX as usize && batch_end <= u32::MAX as usize);
            out.push(
                batch_start as u32,
                batch_end as u32,
                batch_tok,
                ChunkKind::Table,
            );
        }
    }
}

/// Splits an oversized byte range `[pos, end)` to fit within `max_tok`, preferring
/// newline boundaries, then multilingual sentence boundaries (for `Plain` prose),
/// then ASCII spaces, and finally valid UTF-8 character boundaries.
pub(crate) fn split_oversized_with_budget(
    input: &[u8],
    mut pos: usize,
    end: usize,
    max_tok: u16,
    kind: ChunkKind,
    prepared: &PreparedSizer<'_>,
    out: &mut ChunkIndex,
) {
    let max_tok = max_tok.max(1);
    while pos < end {
        let remaining = &input[pos..end];
        let rem_tokens = prepared.count_range(input, pos, end);
        if rem_tokens <= max_tok {
            debug_assert!(pos <= u32::MAX as usize && end <= u32::MAX as usize);
            out.push(pos as u32, end as u32, rem_tokens, kind);
            break;
        }

        // Proportional byte estimate for initial split target.
        let est_bytes =
            ((remaining.len() as u64) * (max_tok as u64) / (rem_tokens as u64)).max(1) as usize;
        let mut cut = (pos + est_bytes).min(end);

        // Shrink if estimate is still over budget.
        let mut tok = prepared.count_range(input, pos, floor_utf8_boundary(input, cut));
        while tok > max_tok && cut > pos + 1 {
            let len = cut - pos;
            cut = pos + (len * 3 / 4).max(1);
            cut = floor_utf8_boundary(input, cut);
            if cut <= pos {
                cut = pos + 1;
                break;
            }
            tok = prepared.count_range(input, pos, cut);
        }

        // Prefer splitting on newline, then sentence boundary (plain prose only),
        // then space, within [pos, cut].
        let window = &input[pos..cut];
        let best_cut = if let Some(nl) = memchr::memrchr(b'\n', window) {
            if nl > 0 {
                pos + nl + 1
            } else {
                floor_utf8_boundary(input, cut)
            }
        } else if let Some(sb) = (kind == ChunkKind::Plain)
            .then(|| find_last_sentence_boundary(window))
            .flatten()
        {
            pos + sb
        } else if let Some(sp) = memchr::memrchr(b' ', window) {
            if sp > 0 {
                pos + sp + 1
            } else {
                floor_utf8_boundary(input, cut)
            }
        } else {
            floor_utf8_boundary(input, cut)
        };

        let final_end = if best_cut <= pos {
            // Guarantee forward progress of at least one full UTF-8 char.
            let mut next = (pos + 1).min(end);
            while next < end && (input[next] & 0xC0) == 0x80 {
                next += 1;
            }
            next
        } else {
            best_cut
        };

        let final_tok = prepared.count_range(input, pos, final_end);
        debug_assert!(pos <= u32::MAX as usize && final_end <= u32::MAX as usize);
        out.push(pos as u32, final_end as u32, final_tok, kind);
        pos = final_end;
    }
}

#[inline]
fn is_sentence_closer(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\'' | ')' | ']' | '\u{00BB}' | '\u{201D}' | '\u{300D}' | '\u{300F}' | '\u{FF09}'
    )
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Finds the last multilingual sentence boundary inside `window` that satisfies
/// the minimum-progress floor (`boundary >= window.len() / 4`).
///
/// Validates full UTF-8 sequences via `std::str::from_utf8` and `char_indices`
/// so unrelated multi-byte characters (such as emoji) can never false-match.
fn find_last_sentence_boundary(window: &[u8]) -> Option<usize> {
    let min_progress = window.len() / 4;
    let s = std::str::from_utf8(window).ok()?;
    let bytes = s.as_bytes();

    for (idx, ch) in s.char_indices().rev() {
        let requires_ws = match ch {
            '.' | '!' | '?' | '\u{061F}' | '\u{06D4}' => true,
            '\u{3002}' | '\u{FF01}' | '\u{FF1F}' => false,
            _ => continue,
        };

        let mut end = idx + ch.len_utf8();
        debug_assert!(s.is_char_boundary(end));

        // Consume optional closing quotes/brackets immediately after the terminator.
        while end < s.len() {
            let next_ch = match s[end..].chars().next() {
                Some(c) if is_sentence_closer(c) => c,
                _ => break,
            };
            end += next_ch.len_utf8();
        }

        // Consume trailing ASCII whitespace.
        let ws_start = end;
        while end < bytes.len() && is_ascii_ws(bytes[end]) {
            end += 1;
        }
        let had_ws = end > ws_start;

        if (!requires_ws || had_ws) && end > 0 {
            if end >= min_progress && s.is_char_boundary(end) {
                return Some(end);
            }
            // Earlier sentence boundaries in the reverse scan would be even smaller.
            if end < min_progress {
                return None;
            }
        }
    }

    None
}

#[inline]
fn trim_leading_ws(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b == b' ' || b == b'\t' {
            s = &s[1..];
        } else {
            break;
        }
    }
    s
}

impl Splitter for TextSplitter {
    fn split_into(&self, input: &[u8], sizer: &dyn TokenSizer, out: &mut ChunkIndex) {
        if input.is_empty() {
            return;
        }

        let prepared = PreparedSizer::new(sizer, input);
        let len = input.len();
        let mut cursor = 0usize;
        let mut span_start: Option<usize> = None;
        let mut span_kind = ChunkKind::Plain;
        let mut in_fence: Option<u8> = None;

        while cursor < len {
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

            if let Some(fence_ch) = in_fence {
                if Self::fence_marker(line_no_nl) == Some(fence_ch) {
                    let s = span_start.take().unwrap_or(cursor);
                    self.push_span(input, s, line_end, ChunkKind::CodeBlock, &prepared, out);
                    in_fence = None;
                }
                cursor = line_end;
                continue;
            }

            if self.markdown {
                if let Some(fence_ch) = Self::fence_marker(line_no_nl) {
                    if let Some(s) = span_start.take() {
                        self.push_span(input, s, cursor, span_kind, &prepared, out);
                    }
                    span_start = Some(cursor);
                    span_kind = ChunkKind::CodeBlock;
                    in_fence = Some(fence_ch);
                    cursor = line_end;
                    continue;
                }

                if Self::is_heading(line_no_nl) {
                    if let Some(s) = span_start.take() {
                        self.push_span(input, s, cursor, span_kind, &prepared, out);
                    }
                    self.push_span(input, cursor, line_end, ChunkKind::Heading, &prepared, out);
                    span_kind = ChunkKind::Plain;
                    cursor = line_end;
                    continue;
                }

                if Self::is_table_row(line_no_nl) && line_end < len {
                    let (delim_end, delim_no_nl) = Self::next_line_bounds(input, line_end);
                    if Self::is_gfm_table_delimiter(delim_no_nl) && delim_end < len {
                        let (first_body_end, first_body_no_nl) =
                            Self::next_line_bounds(input, delim_end);
                        if Self::is_table_row(first_body_no_nl) {
                            if let Some(s) = span_start.take() {
                                self.push_span(input, s, cursor, span_kind, &prepared, out);
                            }
                            let table_start = cursor;
                            let header_end = delim_end;
                            let mut rows: Vec<(usize, usize)> = vec![(delim_end, first_body_end)];
                            let mut table_end = first_body_end;
                            while table_end < len {
                                let (r_end, r_no_nl) = Self::next_line_bounds(input, table_end);
                                if !Self::is_table_row(r_no_nl) {
                                    break;
                                }
                                rows.push((table_end, r_end));
                                table_end = r_end;
                            }
                            self.emit_table_spans(
                                input,
                                table_start,
                                header_end,
                                &rows,
                                &prepared,
                                out,
                            );
                            span_kind = ChunkKind::Plain;
                            cursor = table_end;
                            continue;
                        }
                    }
                }
            }

            if Self::is_blank_line(line_no_nl) {
                if let Some(s) = span_start.take() {
                    self.push_span(input, s, cursor, span_kind, &prepared, out);
                }
                span_kind = ChunkKind::Plain;
            } else if span_start.is_none() {
                span_start = Some(cursor);
                span_kind = ChunkKind::Plain;
            }

            cursor = line_end;
        }

        if let Some(s) = span_start.take() {
            let kind = if in_fence.is_some() {
                ChunkKind::CodeBlock
            } else {
                span_kind
            };
            self.push_span(input, s, len, kind, &prepared, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ByteDiv4;
    impl TokenSizer for ByteDiv4 {
        fn count_tokens(&self, slice: &[u8]) -> u16 {
            slice.len().div_ceil(4).min(u16::MAX as usize) as u16
        }
    }

    #[test]
    fn markdown_headings_code_and_paragraphs() {
        let doc =
            b"# Title\n\nFirst paragraph.\n\n```rust\nfn main() {}\n```\n\nSecond paragraph.\n";
        let splitter = TextSplitter::new(true, ChunkConfig::default());
        let mut out = ChunkIndex::new();
        splitter.split_into(doc, &ByteDiv4, &mut out);

        assert_eq!(out.len(), 4);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::Heading);
        assert_eq!(ChunkKind::from(out.kinds[1]), ChunkKind::Plain);
        assert_eq!(ChunkKind::from(out.kinds[2]), ChunkKind::CodeBlock);
        assert_eq!(ChunkKind::from(out.kinds[3]), ChunkKind::Plain);
        assert_eq!(out.slice(0, doc), b"# Title\n");
        assert_eq!(out.slice(2, doc), b"```rust\nfn main() {}\n```\n");
    }

    #[test]
    fn oversized_persian_never_splits_utf8() {
        let text = "سلام دنیا این یک متن فارسی بسیار طولانی است که نباید وسط کاراکترهای چندبایتی بریده شود. ".repeat(30);
        let bytes = text.as_bytes();
        let cfg = ChunkConfig {
            max_tokens: 16,
            overlap_tokens: 0,
            min_chunk_tokens: 4,
        };
        let splitter = TextSplitter::new(false, cfg);
        let mut out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut out);

        assert!(out.len() > 1);
        for slice in out.iter_slices(bytes) {
            assert!(
                std::str::from_utf8(slice).is_ok(),
                "invalid UTF-8 boundary produced"
            );
        }
    }

    #[test]
    fn oversized_english_splits_at_sentence_boundary() {
        let text = "Alpha sentence ends here. Beta sentence has 3.14159 and https://example.com/a.b inside! Gamma? Delta final words here.";
        let bytes = text.as_bytes();
        let cfg = ChunkConfig {
            max_tokens: 18,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = TextSplitter::new(false, cfg);
        let mut out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut out);

        assert!(out.len() >= 2);
        let first = std::str::from_utf8(out.slice(0, bytes)).unwrap();
        assert!(
            first.ends_with(". ") || first.ends_with("! ") || first.ends_with("? "),
            "expected sentence boundary, got {first:?}"
        );
        // Decimals and URLs must never be split mid-token.
        let joined: String = out
            .iter_slices(bytes)
            .map(|s| std::str::from_utf8(s).unwrap())
            .collect();
        assert_eq!(joined, text);
        for slice in out.iter_slices(bytes) {
            let s = std::str::from_utf8(slice).unwrap();
            assert!(!s.ends_with("3."), "decimal split incorrectly: {s:?}");
            assert!(!s.ends_with("example."), "URL split incorrectly: {s:?}");
        }
    }

    #[test]
    fn oversized_persian_splits_at_sentence_boundary() {
        let text = "این اولین جمله فارسی است؟ جمله دوم با «نقل قول» ادامه دارد» جمله سوم برای آزمایش مرز جمله است. پایان متن آزمایشی اینجاست.";
        let bytes = text.as_bytes();
        let cfg = ChunkConfig {
            max_tokens: 24,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = TextSplitter::new(false, cfg);
        let mut out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut out);

        assert!(out.len() >= 2);
        let first = std::str::from_utf8(out.slice(0, bytes)).unwrap();
        assert!(
            first.ends_with("؟ ") || first.ends_with("» ") || first.ends_with(". "),
            "expected Persian sentence boundary, got {first:?}"
        );
    }

    #[test]
    fn oversized_cjk_splits_at_sentence_boundary() {
        let text = "これは最初の文です。次の文は感嘆符で終わります！さらに質問文もあります？「引用の文」最後の文は少し長めにします。";
        let bytes = text.as_bytes();
        let cfg = ChunkConfig {
            max_tokens: 18,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = TextSplitter::new(false, cfg);
        let mut out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut out);

        assert!(out.len() >= 2);
        let first = std::str::from_utf8(out.slice(0, bytes)).unwrap();
        assert!(
            first.ends_with('。') || first.ends_with('！') || first.ends_with('？'),
            "expected CJK sentence boundary, got {first:?}"
        );
    }

    #[test]
    fn oversized_sentence_boundary_respects_min_progress_floor() {
        let window = b"Hi. word word word word word word word word word word";
        assert!(
            find_last_sentence_boundary(window).is_none(),
            "early boundary < len/4 must fall through"
        );
    }

    #[test]
    fn oversized_code_block_ignores_sentence_boundaries() {
        let code =
            b"```text\nobj.method() obj.other() alpha beta gamma delta epsilon zeta eta\n```\n";
        let cfg = ChunkConfig {
            max_tokens: 12,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = TextSplitter::new(true, cfg);
        let mut out = ChunkIndex::new();
        splitter.split_into(code, &ByteDiv4, &mut out);

        assert!(out.len() >= 2);
        for slice in out.iter_slices(code) {
            let s = std::str::from_utf8(slice).unwrap();
            assert!(
                !s.ends_with(". "),
                "code block should not split on '. ': {s:?}"
            );
        }
    }

    #[test]
    fn gfm_table_splits_by_row_and_preserves_header_metadata() {
        let doc = concat!(
            "| Key | Value |\n",
            "| --- | ----- |\n",
            "| alpha | 1000 |\n",
            "| beta  | 2000 |\n",
            "| gamma | 3000 |\n",
            "| delta | 4000 |\n",
        );
        let bytes = doc.as_bytes();
        let cfg = ChunkConfig {
            max_tokens: 18,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = TextSplitter::new(true, cfg);
        let (idx, meta) = splitter.split_with_metadata(bytes, &ByteDiv4).unwrap();

        assert!(idx.len() >= 2, "expected table to split into >= 2 chunks");
        assert!(idx.kinds.iter().all(|&k| k == ChunkKind::Table as u8));
        assert_eq!(meta.table_header(0), None);
        let expected_hdr = "| Key | Value |\n| --- | ----- |\n";
        let hdr_tok = ByteDiv4.count_tokens(expected_hdr.as_bytes());
        for i in 1..idx.len() {
            assert_eq!(meta.table_header(i), Some(expected_hdr));
            assert!(
                idx.token_lens[i] + hdr_tok <= cfg.max_tokens || idx.token_lens[i] == 1,
                "continuation chunk {} exceeded budget with header: {} + {} > {}",
                i,
                idx.token_lens[i],
                hdr_tok,
                cfg.max_tokens
            );
            let materialized = crate::materialize_chunk_text(bytes, &idx, Some(&meta), i);
            assert!(materialized.starts_with(expected_hdr));
            assert!(materialized.ends_with('\n'));
        }
    }

    #[test]
    fn fenced_table_is_treated_as_code_block_not_table() {
        let doc = concat!(
            "```markdown\n",
            "| Col1 | Col2 |\n",
            "| ---- | ---- |\n",
            "| a    | b    |\n",
            "```\n",
        );
        let splitter = TextSplitter::new(true, ChunkConfig::default());
        let (idx, meta) = splitter
            .split_with_metadata(doc.as_bytes(), &ByteDiv4)
            .unwrap();
        assert_eq!(idx.len(), 1);
        assert_eq!(ChunkKind::from(idx.kinds[0]), ChunkKind::CodeBlock);
        assert_eq!(meta.table_header(0), None);
    }
}
