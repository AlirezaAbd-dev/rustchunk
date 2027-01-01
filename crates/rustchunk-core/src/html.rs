//! Pure-Rust single-pass semantic HTML block splitter.
//!
//! Skips non-content raw-text elements (`<script>`, `<style>`, `<noscript>`, `<template>`,
//! `<svg>`) and HTML comments (`<!-- ... -->`) completely, never merging across skipped
//! boundaries. Emits [`ChunkKind::HtmlBlock`] spans and extracts `<h1>`–`<h6>` heading
//! breadcrumbs in [`HtmlSplitter::split_with_metadata`].

use memchr::{memchr, memmem};

use crate::merge::merge_spans;
use crate::metadata::{compute_chunk_hashes, compute_line_numbers, ChunkMeta};
use crate::text::split_oversized_with_budget;
use crate::{
    validate_input_len, ChunkConfig, ChunkError, ChunkIndex, ChunkKind, PreparedSizer, Splitter,
    TokenSizer,
};

/// Semantic HTML block splitter preserving exact byte offsets into the input.
pub struct HtmlSplitter {
    pub config: ChunkConfig,
}

impl HtmlSplitter {
    #[inline]
    pub fn new(config: ChunkConfig) -> Self {
        Self { config }
    }

    /// Splits HTML bytes into merged, budget-respecting [`ChunkKind::HtmlBlock`] chunks.
    pub fn split(&self, input: &[u8], sizer: &dyn TokenSizer) -> Result<ChunkIndex, ChunkError> {
        validate_input_len(input.len())?;
        let mut out = ChunkIndex::new();
        self.run_scan(input, sizer, &mut out, None);
        Ok(out)
    }

    /// Splits HTML bytes and computes opt-in [`ChunkMeta`] (line numbers, decoded
    /// `<h1>`–`<h6>` heading breadcrumbs, and `xxh3` content hashes).
    pub fn split_with_metadata(
        &self,
        input: &[u8],
        sizer: &dyn TokenSizer,
    ) -> Result<(ChunkIndex, ChunkMeta), ChunkError> {
        validate_input_len(input.len())?;
        let mut out = ChunkIndex::new();
        let mut heading_events: Vec<(usize, usize, String)> = Vec::new();
        self.run_scan(input, sizer, &mut out, Some(&mut heading_events));

        let mut meta = ChunkMeta::new();
        compute_line_numbers(input, &out, &mut meta);
        attach_html_headings(input, &out, &heading_events, &mut meta);
        meta.hashes = compute_chunk_hashes(input, &out);
        Ok((out, meta))
    }

    fn run_scan(
        &self,
        input: &[u8],
        sizer: &dyn TokenSizer,
        out: &mut ChunkIndex,
        mut headings: Option<&mut Vec<(usize, usize, String)>>,
    ) {
        if input.is_empty() {
            return;
        }

        let prepared = PreparedSizer::new(sizer, input);
        let max_tok = self.config.max_tokens.max(1);
        let len = input.len();

        let mut group_raw = ChunkIndex::new();
        let mut seg_start: Option<usize> = None;
        let mut cursor = 0usize;

        while cursor < len {
            let lt_rel = match memchr(b'<', &input[cursor..]) {
                Some(r) => r,
                None => {
                    if seg_start.is_none() {
                        seg_start = Some(cursor);
                    }
                    break;
                }
            };
            let lt = cursor + lt_rel;

            if seg_start.is_none() && !is_all_ascii_ws(&input[cursor..lt]) {
                seg_start = Some(cursor);
            }

            // HTML comment: <!-- ... -->
            if input[lt..].starts_with(b"<!--") {
                if let Some(s) = seg_start.take() {
                    emit_segment(input, s, lt, max_tok, &prepared, &mut group_raw);
                }
                flush_group(&mut group_raw, &self.config, out);
                cursor = match memmem::find(&input[lt + 4..], b"-->") {
                    Some(rel) => lt + 4 + rel + 3,
                    None => len,
                };
                continue;
            }

            // Doctype / processing instruction / declaration: <!...> or <?...>
            if lt + 1 < len && (input[lt + 1] == b'!' || input[lt + 1] == b'?') {
                if let Some(end) = find_tag_end(input, lt + 2) {
                    if seg_start.is_none() {
                        cursor = end;
                        continue;
                    }
                    cursor = end;
                    continue;
                } else {
                    break;
                }
            }

            let Some(tag) = parse_tag(input, lt) else {
                // Stray '<' with no valid tag name: treat as content.
                if seg_start.is_none() {
                    seg_start = Some(lt);
                }
                cursor = lt + 1;
                continue;
            };

            let name = tag.name;

            // Skipped non-content elements: script, style, noscript, template, svg
            if !tag.is_closing && is_skipped_tag(name) {
                if let Some(s) = seg_start.take() {
                    emit_segment(input, s, lt, max_tok, &prepared, &mut group_raw);
                }
                flush_group(&mut group_raw, &self.config, out);
                if tag.is_self_closing {
                    cursor = tag.end;
                } else {
                    let nestable =
                        name.eq_ignore_ascii_case(b"template") || name.eq_ignore_ascii_case(b"svg");
                    cursor = find_matching_skip_close(input, tag.end, name, nestable);
                }
                continue;
            }

            // Heading tags h1..h6: emit atomically and capture breadcrumb event.
            if !tag.is_closing {
                if let Some(level) = heading_level(name) {
                    if let Some(s) = seg_start.take() {
                        emit_segment(input, s, lt, max_tok, &prepared, &mut group_raw);
                    }
                    if tag.is_self_closing {
                        cursor = tag.end;
                        continue;
                    }
                    let close = find_closing_tag(input, tag.end, name);
                    let (inner_end, block_end) = match close {
                        Some((cs, ce)) => (cs, ce),
                        None => (len, len),
                    };
                    if let Some(ref mut list) = headings {
                        let title = extract_heading_text(&input[tag.end..inner_end]);
                        if !title.is_empty() {
                            list.push((lt, level, title));
                        }
                    }
                    emit_segment(input, lt, block_end, max_tok, &prepared, &mut group_raw);
                    cursor = block_end;
                    continue;
                }
            }

            // Atomic block tags: pre, p, tr, li, blockquote
            if !tag.is_closing && !tag.is_self_closing && is_atomic_block_tag(name) {
                if name.eq_ignore_ascii_case(b"pre") {
                    if let Some(s) = seg_start.take() {
                        emit_segment(input, s, lt, max_tok, &prepared, &mut group_raw);
                    }
                    let block_end = find_closing_tag(input, tag.end, name)
                        .map(|(_, ce)| ce)
                        .unwrap_or(len);
                    emit_segment(input, lt, block_end, max_tok, &prepared, &mut group_raw);
                    cursor = block_end;
                    continue;
                }

                // For p/tr/li/blockquote, keep atomic if matching close appears before any
                // skipped element or nested block tag.
                if let Some(block_end) = find_simple_atomic_close(input, tag.end, name) {
                    if let Some(s) = seg_start.take() {
                        emit_segment(input, s, lt, max_tok, &prepared, &mut group_raw);
                    }
                    emit_segment(input, lt, block_end, max_tok, &prepared, &mut group_raw);
                    cursor = block_end;
                    continue;
                }
            }

            // Semantic block / container boundaries
            if is_block_tag(name) {
                if let Some(s) = seg_start.take() {
                    emit_segment(input, s, lt, max_tok, &prepared, &mut group_raw);
                }
                cursor = tag.end;
                continue;
            }

            // Inline tag: remain in the current segment.
            if seg_start.is_none() {
                seg_start = Some(lt);
            }
            cursor = tag.end;
        }

        if let Some(s) = seg_start.take() {
            emit_segment(input, s, len, max_tok, &prepared, &mut group_raw);
        }
        flush_group(&mut group_raw, &self.config, out);
    }
}

impl Splitter for HtmlSplitter {
    #[inline]
    fn emits_merged(&self) -> bool {
        true
    }

    fn split_into(&self, input: &[u8], sizer: &dyn TokenSizer, out: &mut ChunkIndex) {
        out.clear();
        self.run_scan(input, sizer, out, None);
    }
}

struct ParsedTag<'a> {
    name: &'a [u8],
    end: usize,
    is_closing: bool,
    is_self_closing: bool,
}

fn find_tag_end(input: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut quote: Option<u8> = None;
    while i < input.len() {
        let b = input[i];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn parse_tag(input: &[u8], lt: usize) -> Option<ParsedTag<'_>> {
    let len = input.len();
    let mut i = lt + 1;
    if i >= len {
        return None;
    }
    let is_closing = input[i] == b'/';
    if is_closing {
        i += 1;
    }
    let name_start = i;
    while i < len {
        let b = input[i];
        if b.is_ascii_alphanumeric() || b == b'-' || b == b':' || b == b'_' {
            i += 1;
        } else {
            break;
        }
    }
    if i == name_start {
        return None;
    }
    let name = &input[name_start..i];
    let end = find_tag_end(input, i)?;
    let mut j = end - 1;
    while j > i && is_ascii_ws(input[j - 1]) {
        j -= 1;
    }
    let is_self_closing = !is_closing && j > i && input[j - 1] == b'/';
    Some(ParsedTag {
        name,
        end,
        is_closing,
        is_self_closing,
    })
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C)
}

#[inline]
fn is_all_ascii_ws(slice: &[u8]) -> bool {
    slice.iter().all(|&b| is_ascii_ws(b))
}

fn trim_ws_span(input: &[u8], mut start: usize, mut end: usize) -> (usize, usize) {
    while start < end && is_ascii_ws(input[start]) {
        start += 1;
    }
    while end > start && is_ascii_ws(input[end - 1]) {
        end -= 1;
    }
    (start, end)
}

fn emit_segment(
    input: &[u8],
    start: usize,
    end: usize,
    max_tok: u16,
    prepared: &PreparedSizer<'_>,
    out: &mut ChunkIndex,
) {
    let (s, e) = trim_ws_span(input, start, end);
    if s >= e {
        return;
    }
    let tok = prepared.count_range(input, s, e);
    if tok <= max_tok {
        debug_assert!(s <= u32::MAX as usize && e <= u32::MAX as usize);
        out.push(s as u32, e as u32, tok, ChunkKind::HtmlBlock);
    } else {
        split_oversized_with_budget(input, s, e, max_tok, ChunkKind::HtmlBlock, prepared, out);
    }
}

fn flush_group(group_raw: &mut ChunkIndex, config: &ChunkConfig, out: &mut ChunkIndex) {
    if group_raw.is_empty() {
        return;
    }
    let mut merged = ChunkIndex::new();
    merge_spans(group_raw, config, &mut merged);
    out.extend_offset(&merged, 0);
    group_raw.clear();
}

#[inline]
fn is_skipped_tag(name: &[u8]) -> bool {
    name.eq_ignore_ascii_case(b"script")
        || name.eq_ignore_ascii_case(b"style")
        || name.eq_ignore_ascii_case(b"noscript")
        || name.eq_ignore_ascii_case(b"template")
        || name.eq_ignore_ascii_case(b"svg")
}

#[inline]
fn heading_level(name: &[u8]) -> Option<usize> {
    if name.len() == 2 && (name[0] == b'h' || name[0] == b'H') {
        let d = name[1];
        if (b'1'..=b'6').contains(&d) {
            return Some((d - b'0') as usize);
        }
    }
    None
}

#[inline]
fn is_atomic_block_tag(name: &[u8]) -> bool {
    name.eq_ignore_ascii_case(b"p")
        || name.eq_ignore_ascii_case(b"pre")
        || name.eq_ignore_ascii_case(b"tr")
        || name.eq_ignore_ascii_case(b"li")
        || name.eq_ignore_ascii_case(b"blockquote")
}

#[inline]
fn is_block_tag(name: &[u8]) -> bool {
    heading_level(name).is_some()
        || is_atomic_block_tag(name)
        || name.eq_ignore_ascii_case(b"article")
        || name.eq_ignore_ascii_case(b"section")
        || name.eq_ignore_ascii_case(b"main")
        || name.eq_ignore_ascii_case(b"nav")
        || name.eq_ignore_ascii_case(b"aside")
        || name.eq_ignore_ascii_case(b"header")
        || name.eq_ignore_ascii_case(b"footer")
        || name.eq_ignore_ascii_case(b"div")
        || name.eq_ignore_ascii_case(b"ul")
        || name.eq_ignore_ascii_case(b"ol")
        || name.eq_ignore_ascii_case(b"table")
        || name.eq_ignore_ascii_case(b"thead")
        || name.eq_ignore_ascii_case(b"tbody")
        || name.eq_ignore_ascii_case(b"hr")
}

fn find_matching_skip_close(input: &[u8], start: usize, tag_name: &[u8], nestable: bool) -> usize {
    let len = input.len();
    let mut pos = start;
    let mut depth = 1usize;
    while pos < len {
        let Some(rel) = memchr(b'<', &input[pos..]) else {
            return len;
        };
        let lt = pos + rel;
        if let Some(tag) = parse_tag(input, lt) {
            if tag.name.eq_ignore_ascii_case(tag_name) {
                if tag.is_closing {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return tag.end;
                    }
                } else if nestable && !tag.is_self_closing {
                    depth += 1;
                }
                pos = tag.end;
                continue;
            }
        }
        pos = lt + 1;
    }
    len
}

fn find_closing_tag(input: &[u8], start: usize, tag_name: &[u8]) -> Option<(usize, usize)> {
    let len = input.len();
    let mut pos = start;
    while pos < len {
        let rel = memchr(b'<', &input[pos..])?;
        let lt = pos + rel;
        if let Some(tag) = parse_tag(input, lt) {
            if tag.is_closing && tag.name.eq_ignore_ascii_case(tag_name) {
                return Some((lt, tag.end));
            }
            pos = tag.end;
        } else {
            pos = lt + 1;
        }
    }
    None
}

fn find_simple_atomic_close(input: &[u8], start: usize, tag_name: &[u8]) -> Option<usize> {
    let len = input.len();
    let mut pos = start;
    while pos < len {
        let rel = memchr(b'<', &input[pos..])?;
        let lt = pos + rel;
        if input[lt..].starts_with(b"<!--") {
            return None;
        }
        if let Some(tag) = parse_tag(input, lt) {
            if tag.is_closing && tag.name.eq_ignore_ascii_case(tag_name) {
                return Some(tag.end);
            }
            if is_skipped_tag(tag.name) || is_block_tag(tag.name) {
                return None;
            }
            pos = tag.end;
        } else {
            pos = lt + 1;
        }
    }
    None
}

/// Strips nested tags, decodes basic HTML entities, collapses ASCII whitespace, and trims.
fn extract_heading_text(raw: &[u8]) -> String {
    let mut stripped = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        match memchr(b'<', &raw[pos..]) {
            Some(rel) => {
                stripped.extend_from_slice(&raw[pos..pos + rel]);
                let lt = pos + rel;
                if let Some(end) = find_tag_end(raw, lt + 1) {
                    pos = end;
                } else {
                    break;
                }
            }
            None => {
                stripped.extend_from_slice(&raw[pos..]);
                break;
            }
        }
    }

    let decoded = decode_basic_entities(&String::from_utf8_lossy(&stripped));
    let mut out = String::with_capacity(decoded.len());
    let mut prev_ws = true;
    for ch in decoded.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn decode_basic_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        if let Some(after) = rest.strip_prefix("&amp;") {
            out.push('&');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&lt;") {
            out.push('<');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&gt;") {
            out.push('>');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&quot;") {
            out.push('"');
            rest = after;
        } else if let Some(after) = rest
            .strip_prefix("&#39;")
            .or_else(|| rest.strip_prefix("&apos;"))
        {
            out.push('\'');
            rest = after;
        } else {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

fn attach_html_headings(
    input: &[u8],
    index: &ChunkIndex,
    heading_events: &[(usize, usize, String)],
    meta: &mut ChunkMeta,
) {
    let n = index.len();
    meta.heading_offsets.clear();
    meta.heading_ids.clear();
    meta.heading_offsets.reserve(n + 1);
    if n == 0 {
        return;
    }

    let mut intern_map = meta.build_intern_map();
    let interned_events: Vec<(usize, usize, u32)> = heading_events
        .iter()
        .map(|(pos, level, title)| {
            let id = meta.intern_with_map(&mut intern_map, title);
            (*pos, *level, id)
        })
        .collect();

    let mut stack: [Option<u32>; 6] = [None; 6];
    let mut ev_idx = 0usize;

    for i in 0..n {
        let mut anchor = index.starts[i] as usize;
        let e = index.ends[i] as usize;
        while anchor < e && is_ascii_ws(input[anchor]) {
            anchor += 1;
        }

        while ev_idx < interned_events.len() && interned_events[ev_idx].0 <= anchor {
            let (_, level, id) = interned_events[ev_idx];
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
    fn skips_scripts_styles_and_comments_without_bridging() {
        let html = br#"<html><head><style>.a{color:red}</style><script>const x = 1;</script></head><body><!-- secret --><p>Hello world.</p><script type="text/javascript">alert(2)</script><p>Second block.</p><svg><path d="M0 0"/></svg><noscript>No JS</noscript><template><div>Hidden</div></template><p>Final.</p></body></html>"#;
        let cfg = ChunkConfig {
            max_tokens: 200,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = HtmlSplitter::new(cfg);
        let idx = splitter.split(html, &ByteDiv4).unwrap();
        assert!(!idx.is_empty());
        let joined: String = (0..idx.len())
            .map(|i| String::from_utf8_lossy(idx.slice(i, html)).into_owned())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(joined.contains("Hello world."));
        assert!(joined.contains("Second block."));
        assert!(joined.contains("Final."));
        for forbidden in [
            "color:red",
            "const x",
            "secret",
            "alert(2)",
            "M0 0",
            "No JS",
            "Hidden",
        ] {
            assert!(
                !joined.contains(forbidden),
                "unexpectedly emitted {forbidden:?} in {joined:?}"
            );
        }
        assert!(idx.kinds.iter().all(|&k| k == ChunkKind::HtmlBlock as u8));
    }

    #[test]
    fn extracts_heading_breadcrumbs_with_entities_and_nested_tags() {
        let html = br#"<article><h1>Docs &amp; <span>API</span></h1><section><h2>Auth &lt;v2&gt;</h2><p>Use &#39;Bearer&#39; tokens.</p><h3>OAuth &quot;Flow&quot;</h3><p>Redirect URI.</p></section><section><h2>Limits</h2><p>100 req/s.</p></section></article>"#;
        let cfg = ChunkConfig {
            max_tokens: 10,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = HtmlSplitter::new(cfg);
        let (idx, meta) = splitter.split_with_metadata(html, &ByteDiv4).unwrap();
        assert!(idx.len() >= 4);

        let find_chunk = |needle: &str| {
            (0..idx.len())
                .find(|&i| String::from_utf8_lossy(idx.slice(i, html)).contains(needle))
                .expect(needle)
        };
        assert_eq!(
            meta.heading_path(find_chunk("Use &#39;Bearer&#39;")),
            vec!["Docs & API", "Auth <v2>"]
        );
        assert_eq!(
            meta.heading_path(find_chunk("Redirect URI.")),
            vec!["Docs & API", "Auth <v2>", "OAuth \"Flow\""]
        );
        assert_eq!(
            meta.heading_path(find_chunk("100 req/s.")),
            vec!["Docs & API", "Limits"]
        );
        assert_eq!(meta.hashes().len(), idx.len());
    }

    #[test]
    fn malformed_and_unclosed_html_never_panics() {
        let cases: &[&[u8]] = &[
            b"",
            b"<",
            b"</",
            b"<div",
            b"<!-- unclosed comment",
            b"<script>unclosed script",
            b"<svg><svg>nested unclosed",
            b"<h1>No close <p>para",
            b"<><<>>plain text",
        ];
        let splitter = HtmlSplitter::new(ChunkConfig::default());
        for case in cases {
            let (idx, meta) = splitter.split_with_metadata(case, &ByteDiv4).unwrap();
            assert_eq!(idx.len(), meta.len());
        }
    }
}
