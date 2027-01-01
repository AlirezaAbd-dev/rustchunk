//! Opt-in structural metadata sidecar (`ChunkMeta`) for line numbers,
//! Markdown heading breadcrumbs, and AST symbol attribution.
//!
//! Kept completely separate from [`ChunkIndex`] so the default zero-copy SoA
//! fast path pays zero memory or CPU overhead when metadata is not requested.

use std::collections::HashMap;

use memchr::{memchr, memchr_iter};

use crate::text::TextSplitter;
use crate::ChunkIndex;

/// Sentinel stored in [`ChunkMeta::symbol_ids`] and [`ChunkMeta::parent_symbol_ids`]
/// when a chunk has no associated symbol or parent container.
pub const NO_META: u32 = u32::MAX;

/// Structure-of-Arrays (SoA) metadata sidecar paired 1:1 with a [`ChunkIndex`].
///
/// Uses an interned string arena (`strings`) and Compressed Sparse Row (CSR) encoding
/// for Markdown heading breadcrumbs (`heading_offsets` / `heading_ids`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ChunkMeta {
    pub line_starts: Vec<u32>,
    pub line_ends: Vec<u32>,
    pub strings: Vec<String>,
    pub symbol_ids: Vec<u32>,
    pub parent_symbol_ids: Vec<u32>,
    pub heading_offsets: Vec<u32>,
    pub heading_ids: Vec<u32>,
}

impl ChunkMeta {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.line_starts.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.line_starts.is_empty()
    }

    #[inline]
    pub fn line_starts(&self) -> &[u32] {
        &self.line_starts
    }

    #[inline]
    pub fn line_ends(&self) -> &[u32] {
        &self.line_ends
    }

    #[inline]
    pub fn symbol(&self, i: usize) -> Option<&str> {
        let id = *self.symbol_ids.get(i)?;
        if id == NO_META {
            None
        } else {
            self.strings.get(id as usize).map(String::as_str)
        }
    }

    #[inline]
    pub fn parent_symbol(&self, i: usize) -> Option<&str> {
        let id = *self.parent_symbol_ids.get(i)?;
        if id == NO_META {
            None
        } else {
            self.strings.get(id as usize).map(String::as_str)
        }
    }

    pub fn heading_path(&self, i: usize) -> Vec<&str> {
        if self.heading_offsets.len() <= i + 1 {
            return Vec::new();
        }
        let s = self.heading_offsets[i] as usize;
        let e = self.heading_offsets[i + 1] as usize;
        self.heading_ids[s..e]
            .iter()
            .filter_map(|&id| self.strings.get(id as usize).map(String::as_str))
            .collect()
    }

    /// Interns `s` into the arena, deduplicating against existing entries.
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(pos) = self.strings.iter().position(|existing| existing == s) {
            return pos as u32;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_owned());
        id
    }

    /// Interns `s` using an external map for O(1) amortized deduplication during batch builds.
    pub(crate) fn intern_with_map(&mut self, map: &mut HashMap<String, u32>, s: &str) -> u32 {
        if let Some(&id) = map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_owned());
        map.insert(s.to_owned(), id);
        id
    }

    /// Builds a `HashMap` view of strings already stored in the arena.
    fn build_intern_map(&self) -> HashMap<String, u32> {
        let mut map = HashMap::with_capacity(self.strings.len());
        for (i, s) in self.strings.iter().enumerate() {
            map.insert(s.clone(), i as u32);
        }
        map
    }
}

/// Source-code AST symbol span captured during parsing and mapped onto merged chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolSpan {
    pub start: u32,
    pub end: u32,
    pub symbol: String,
    pub parent_symbol: Option<String>,
}

/// Computes 1-based inclusive `(line_start, line_end)` numbers for each chunk using
/// SIMD `memchr::memchr_iter(b'\n', input)`.
///
/// For non-empty chunks `[s, e)`, `line_end` probes `e - 1` so a trailing `\n` does
/// not spill onto the next line. Handles LF, CRLF, and overlapping chunks cleanly.
pub fn compute_line_numbers(input: &[u8], index: &ChunkIndex, meta: &mut ChunkMeta) {
    let n = index.len();
    meta.line_starts.clear();
    meta.line_ends.clear();
    meta.line_starts.reserve(n);
    meta.line_ends.reserve(n);

    if n == 0 {
        return;
    }

    let newlines: Vec<usize> = memchr_iter(b'\n', input).collect();

    for i in 0..n {
        let s = index.starts[i] as usize;
        let e = index.ends[i] as usize;
        let line_start = (newlines.partition_point(|&nl| nl < s) + 1) as u32;
        let end_probe = if e > s { e - 1 } else { s };
        let line_end = (newlines.partition_point(|&nl| nl < end_probe) + 1) as u32;
        meta.line_starts.push(line_start);
        meta.line_ends.push(line_end.max(line_start));
    }
}

/// Parses an ATX heading line (`#`..`######` followed by `' '` or `'\t'`),
/// returning `(level_1_to_6, cleaned_title_bytes)`.
fn parse_atx_heading(line_no_nl: &[u8]) -> Option<(usize, &[u8])> {
    let mut i = 0usize;
    while i < line_no_nl.len() && (line_no_nl[i] == b' ' || line_no_nl[i] == b'\t') {
        i += 1;
    }
    let trimmed = &line_no_nl[i..];

    let mut level = 0usize;
    while level < trimmed.len() && level < 7 && trimmed[level] == b'#' {
        level += 1;
    }
    if !(1..=6).contains(&level)
        || level >= trimmed.len()
        || (trimmed[level] != b' ' && trimmed[level] != b'\t')
    {
        return None;
    }

    let mut content = &trimmed[level..];
    // Strip leading whitespace.
    while let Some(&b) = content.first() {
        if b == b' ' || b == b'\t' {
            content = &content[1..];
        } else {
            break;
        }
    }
    // Strip trailing whitespace / '\r'.
    while let Some(&b) = content.last() {
        if b == b' ' || b == b'\t' || b == b'\r' {
            content = &content[..content.len() - 1];
        } else {
            break;
        }
    }
    // Strip optional closing ATX hashes preceded by whitespace.
    let mut end = content.len();
    while end > 0 && content[end - 1] == b'#' {
        end -= 1;
    }
    if end < content.len() {
        if end == 0 {
            content = &[];
        } else if content[end - 1] == b' ' || content[end - 1] == b'\t' {
            let mut trimmed_end = end;
            while trimmed_end > 0
                && (content[trimmed_end - 1] == b' ' || content[trimmed_end - 1] == b'\t')
            {
                trimmed_end -= 1;
            }
            content = &content[..trimmed_end];
        }
    }

    Some((level, content))
}

#[inline]
fn first_non_ws_byte(input: &[u8], start: usize, end: usize) -> usize {
    let mut pos = start;
    while pos < end {
        let b = input[pos];
        if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
            pos += 1;
        } else {
            break;
        }
    }
    pos
}

/// Computes fence-aware Markdown heading breadcrumbs for each chunk in a single linear pass
/// and stores them in CSR format (`meta.heading_offsets`, `meta.heading_ids`).
///
/// `#` lines inside CommonMark fenced code blocks (```` ``` ```` and `~~~`) are ignored.
/// Each chunk receives the active heading stack at its first non-whitespace byte, so a chunk
/// starting with a heading includes that heading in its breadcrumb.
pub fn compute_markdown_headings(input: &[u8], index: &ChunkIndex, meta: &mut ChunkMeta) {
    let n = index.len();
    meta.heading_offsets.clear();
    meta.heading_ids.clear();
    meta.heading_offsets.reserve(n + 1);

    if n == 0 {
        return;
    }

    let mut intern_map = meta.build_intern_map();

    // Collect heading events `(byte_start, level_1_to_6, interned_id)` in a single pass.
    let mut events: Vec<(usize, usize, u32)> = Vec::new();
    let len = input.len();
    let mut cursor = 0usize;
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
            if TextSplitter::fence_marker(line_no_nl) == Some(fence_ch) {
                in_fence = None;
            }
            cursor = line_end;
            continue;
        }

        if let Some(fence_ch) = TextSplitter::fence_marker(line_no_nl) {
            in_fence = Some(fence_ch);
            cursor = line_end;
            continue;
        }

        if let Some((level, title_bytes)) = parse_atx_heading(line_no_nl) {
            let title = String::from_utf8_lossy(title_bytes);
            if !title.is_empty() {
                let id = meta.intern_with_map(&mut intern_map, title.as_ref());
                events.push((cursor, level, id));
            }
        }

        cursor = line_end;
    }

    // Walk chunks in order while advancing the 6-level heading stack through events.
    let mut stack: [Option<u32>; 6] = [None; 6];
    let mut ev_idx = 0usize;

    for i in 0..n {
        let s = index.starts[i] as usize;
        let e = index.ends[i] as usize;
        let anchor = first_non_ws_byte(input, s, e);

        while ev_idx < events.len() && events[ev_idx].0 <= anchor {
            let (_, level, id) = events[ev_idx];
            stack[level - 1] = Some(id);
            for slot in &mut stack[level..] {
                *slot = None;
            }
            ev_idx += 1;
        }

        meta.heading_offsets.push(meta.heading_ids.len() as u32);
        for slot in &stack {
            if let Some(id) = *slot {
                meta.heading_ids.push(id);
            }
        }
    }
    meta.heading_offsets.push(meta.heading_ids.len() as u32);
}

/// Maps collected [`SymbolSpan`]s onto post-merge [`ChunkIndex`] spans in a single pass.
///
/// - Oversized symbols split across multiple chunks propagate their `symbol` and
///   `parent_symbol` to every sub-chunk overlapping `[span.start, span.end)`.
/// - Merged small sibling spans take the first overlapping symbol (and its enclosing
///   `parent_symbol` if any).
pub fn attach_symbol_spans(spans: &[SymbolSpan], index: &ChunkIndex, meta: &mut ChunkMeta) {
    let n = index.len();
    meta.symbol_ids.clear();
    meta.parent_symbol_ids.clear();
    meta.symbol_ids.resize(n, NO_META);
    meta.parent_symbol_ids.resize(n, NO_META);

    if n == 0 || spans.is_empty() {
        return;
    }

    let mut intern_map = meta.build_intern_map();
    let mut sp_idx = 0usize;

    for i in 0..n {
        let cs = index.starts[i];
        let ce = index.ends[i];

        // Advance past spans that end strictly before this chunk starts.
        while sp_idx < spans.len() && spans[sp_idx].end <= cs {
            sp_idx += 1;
        }

        if sp_idx < spans.len() && spans[sp_idx].start < ce {
            let sp = &spans[sp_idx];
            let sym_id = meta.intern_with_map(&mut intern_map, &sp.symbol);
            meta.symbol_ids[i] = sym_id;
            if let Some(ref parent) = sp.parent_symbol {
                let parent_id = meta.intern_with_map(&mut intern_map, parent);
                meta.parent_symbol_ids[i] = parent_id;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChunkKind;

    #[test]
    fn line_numbers_lf_crlf_trailing_newline_and_overlap() {
        let lf = b"line1\nline2\nline3\n";
        let mut idx = ChunkIndex::new();
        idx.push(0, 6, 2, ChunkKind::Plain); // "line1\n"
        idx.push(6, 12, 2, ChunkKind::Plain); // "line2\n"
        idx.push(6, 18, 4, ChunkKind::Plain); // overlapping "line2\nline3\n"
        let mut meta = ChunkMeta::new();
        compute_line_numbers(lf, &idx, &mut meta);
        assert_eq!(meta.line_starts(), &[1, 2, 2]);
        assert_eq!(meta.line_ends(), &[1, 2, 3]);

        let crlf = b"a\r\nb\r\nc";
        let mut idx2 = ChunkIndex::new();
        idx2.push(0, 3, 1, ChunkKind::Plain); // "a\r\n"
        idx2.push(3, 6, 1, ChunkKind::Plain); // "b\r\n"
        idx2.push(6, 7, 1, ChunkKind::Plain); // "c"
        let mut meta2 = ChunkMeta::new();
        compute_line_numbers(crlf, &idx2, &mut meta2);
        assert_eq!(meta2.line_starts(), &[1, 2, 3]);
        assert_eq!(meta2.line_ends(), &[1, 2, 3]);
    }

    #[test]
    fn markdown_headings_fence_isolation_and_stack_reset() {
        let doc = concat!(
            "# Top\n\n",
            "## Sub A\n\n",
            "```bash\n",
            "# NOT A HEADING\n",
            "echo hi\n",
            "```\n\n",
            "### Deep\n\n",
            "~~~python\n",
            "## ALSO NOT A HEADING\n",
            "~~~\n\n",
            "## Sub B\n\n",
            "Body under Sub B.\n",
        )
        .as_bytes();

        let mut idx = ChunkIndex::new();
        let h1_pos = 0u32;
        let h2a_pos = doc.windows(8).position(|w| w == b"## Sub A").unwrap() as u32;
        let h3_pos = doc.windows(8).position(|w| w == b"### Deep").unwrap() as u32;
        let h2b_pos = doc.windows(8).position(|w| w == b"## Sub B").unwrap() as u32;
        let body_pos = doc.windows(4).position(|w| w == b"Body").unwrap() as u32;

        idx.push(h1_pos, h2a_pos, 4, ChunkKind::Heading);
        idx.push(h2a_pos, h3_pos, 8, ChunkKind::Plain);
        idx.push(h3_pos, h2b_pos, 8, ChunkKind::Plain);
        idx.push(h2b_pos, body_pos, 4, ChunkKind::Heading);
        idx.push(body_pos, doc.len() as u32, 4, ChunkKind::Plain);

        let mut meta = ChunkMeta::new();
        compute_markdown_headings(doc, &idx, &mut meta);

        assert_eq!(meta.heading_path(0), vec!["Top"]);
        assert_eq!(meta.heading_path(1), vec!["Top", "Sub A"]);
        assert_eq!(meta.heading_path(2), vec!["Top", "Sub A", "Deep"]);
        assert_eq!(meta.heading_path(3), vec!["Top", "Sub B"]);
        assert_eq!(meta.heading_path(4), vec!["Top", "Sub B"]);
    }

    #[test]
    fn symbol_span_propagation_and_sibling_merge() {
        let mut idx = ChunkIndex::new();
        // Oversized function split across two chunks.
        idx.push(0, 50, 20, ChunkKind::AstSymbol);
        idx.push(50, 100, 20, ChunkKind::AstSymbol);
        // Merged chunk containing two small sibling functions.
        idx.push(100, 160, 15, ChunkKind::AstSymbol);

        let spans = vec![
            SymbolSpan {
                start: 0,
                end: 100,
                symbol: "big_fn".to_owned(),
                parent_symbol: Some("MyStruct".to_owned()),
            },
            SymbolSpan {
                start: 100,
                end: 125,
                symbol: "first_small".to_owned(),
                parent_symbol: Some("MyStruct".to_owned()),
            },
            SymbolSpan {
                start: 130,
                end: 160,
                symbol: "second_small".to_owned(),
                parent_symbol: Some("MyStruct".to_owned()),
            },
        ];

        let mut meta = ChunkMeta::new();
        attach_symbol_spans(&spans, &idx, &mut meta);

        assert_eq!(meta.symbol(0), Some("big_fn"));
        assert_eq!(meta.parent_symbol(0), Some("MyStruct"));
        assert_eq!(meta.symbol(1), Some("big_fn"));
        assert_eq!(meta.parent_symbol(1), Some("MyStruct"));
        assert_eq!(meta.symbol(2), Some("first_small"));
        assert_eq!(meta.parent_symbol(2), Some("MyStruct"));
    }
}
