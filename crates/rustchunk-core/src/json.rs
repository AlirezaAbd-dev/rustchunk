//! Pure-Rust single-pass byte-span JSON & OpenAPI structural splitter.
//!
//! Scans JSON into a flat arena of exact byte spans without allocating a DOM tree,
//! using SIMD `memchr::memchr2` for fast string skipping. Falls back cleanly to
//! [`TextSplitter`] on malformed/truncated JSON or nesting deeper than `MAX_JSON_DEPTH` (128).

use std::borrow::Cow;
use std::collections::HashMap;

use memchr::{memchr, memchr2};

use crate::metadata::{compute_chunk_hashes, compute_line_numbers, ChunkMeta, NO_META};
use crate::text::{split_oversized_with_budget, TextSplitter};
use crate::{
    validate_input_len, ChunkConfig, ChunkError, ChunkIndex, ChunkKind, PreparedSizer, Splitter,
    TokenSizer,
};

const MAX_JSON_DEPTH: usize = 128;
const NO_NODE: u32 = u32::MAX;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum JsonKind {
    Object,
    Array,
    Scalar,
}

#[derive(Copy, Clone, Debug)]
struct JsonNode {
    start: u32,
    end: u32,
    key_start: u32,
    key_end: u32,
    has_key: bool,
    kind: JsonKind,
    first_child: u32,
    next_sibling: u32,
}

struct ChunkMetaRecord {
    path_keys: Vec<u32>,
    symbol: Option<u32>,
    parent_symbol: Option<u32>,
}

struct JsonScanner<'a> {
    input: &'a [u8],
    pos: usize,
    nodes: Vec<JsonNode>,
}

impl<'a> JsonScanner<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            pos: 0,
            nodes: Vec::new(),
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.input.len() {
            match self.input[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    /// Scans a JSON string starting at the opening `"`. Returns `(inner_start, inner_end)`.
    fn scan_string(&mut self) -> Option<(usize, usize)> {
        let len = self.input.len();
        if self.pos >= len || self.input[self.pos] != b'"' {
            return None;
        }
        let inner_start = self.pos + 1;
        let mut cursor = inner_start;
        while cursor < len {
            let rel = memchr2(b'"', b'\\', &self.input[cursor..])?;
            let idx = cursor + rel;
            // Reject unescaped control bytes < 0x20 per RFC 8259.
            if self.input[cursor..idx].iter().any(|&b| b < 0x20) {
                return None;
            }
            if self.input[idx] == b'"' {
                self.pos = idx + 1;
                return Some((inner_start, idx));
            }
            // Backslash escape: advance past the escape sequence.
            let esc_pos = idx + 1;
            if esc_pos >= len {
                return None;
            }
            match self.input[esc_pos] {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => cursor = esc_pos + 1,
                b'u' => {
                    if esc_pos + 4 >= len {
                        return None;
                    }
                    if !self.input[esc_pos + 1..esc_pos + 5]
                        .iter()
                        .all(|b| b.is_ascii_hexdigit())
                    {
                        return None;
                    }
                    cursor = esc_pos + 5;
                }
                _ => return None,
            }
        }
        None
    }

    fn scan_number(&mut self) -> Option<()> {
        let len = self.input.len();
        if self.pos >= len {
            return None;
        }
        if self.input[self.pos] == b'-' {
            self.pos += 1;
            if self.pos >= len {
                return None;
            }
        }
        match self.input[self.pos] {
            b'0' => self.pos += 1,
            b'1'..=b'9' => {
                self.pos += 1;
                while self.pos < len && self.input[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            _ => return None,
        }
        if self.pos < len && self.input[self.pos] == b'.' {
            self.pos += 1;
            if self.pos >= len || !self.input[self.pos].is_ascii_digit() {
                return None;
            }
            while self.pos < len && self.input[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < len && (self.input[self.pos] == b'e' || self.input[self.pos] == b'E') {
            self.pos += 1;
            if self.pos < len && (self.input[self.pos] == b'+' || self.input[self.pos] == b'-') {
                self.pos += 1;
            }
            if self.pos >= len || !self.input[self.pos].is_ascii_digit() {
                return None;
            }
            while self.pos < len && self.input[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        Some(())
    }

    fn parse_root(&mut self) -> Option<u32> {
        self.skip_ws();
        let root = self.parse_value(0, None, None)?;
        self.skip_ws();
        if self.pos != self.input.len() {
            return None;
        }
        Some(root)
    }

    fn parse_value(
        &mut self,
        depth: usize,
        member_start: Option<usize>,
        key_span: Option<(usize, usize)>,
    ) -> Option<u32> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        let val_start = member_start.unwrap_or(self.pos);
        if self.pos >= self.input.len() {
            return None;
        }

        let node_id = self.nodes.len() as u32;
        let (has_key, key_start, key_end) = match key_span {
            Some((ks, ke)) => (true, ks as u32, ke as u32),
            None => (false, 0, 0),
        };

        let first = self.input[self.pos];
        match first {
            b'{' => {
                self.pos += 1;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: 0,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Object,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                self.skip_ws();
                let mut first_child = NO_NODE;
                let mut prev_child = NO_NODE;
                if self.pos < self.input.len() && self.input[self.pos] == b'}' {
                    self.pos += 1;
                } else {
                    loop {
                        self.skip_ws();
                        let m_start = self.pos;
                        let (ks, ke) = self.scan_string()?;
                        self.skip_ws();
                        if self.pos >= self.input.len() || self.input[self.pos] != b':' {
                            return None;
                        }
                        self.pos += 1;
                        let child_id =
                            self.parse_value(depth + 1, Some(m_start), Some((ks, ke)))?;
                        if first_child == NO_NODE {
                            first_child = child_id;
                        } else {
                            self.nodes[prev_child as usize].next_sibling = child_id;
                        }
                        prev_child = child_id;
                        self.skip_ws();
                        if self.pos >= self.input.len() {
                            return None;
                        }
                        match self.input[self.pos] {
                            b',' => self.pos += 1,
                            b'}' => {
                                self.pos += 1;
                                break;
                            }
                            _ => return None,
                        }
                    }
                }
                self.nodes[node_id as usize].end = self.pos as u32;
                self.nodes[node_id as usize].first_child = first_child;
                Some(node_id)
            }
            b'[' => {
                self.pos += 1;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: 0,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Array,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                self.skip_ws();
                let mut first_child = NO_NODE;
                let mut prev_child = NO_NODE;
                if self.pos < self.input.len() && self.input[self.pos] == b']' {
                    self.pos += 1;
                } else {
                    loop {
                        let child_id = self.parse_value(depth + 1, None, None)?;
                        if first_child == NO_NODE {
                            first_child = child_id;
                        } else {
                            self.nodes[prev_child as usize].next_sibling = child_id;
                        }
                        prev_child = child_id;
                        self.skip_ws();
                        if self.pos >= self.input.len() {
                            return None;
                        }
                        match self.input[self.pos] {
                            b',' => self.pos += 1,
                            b']' => {
                                self.pos += 1;
                                break;
                            }
                            _ => return None,
                        }
                    }
                }
                self.nodes[node_id as usize].end = self.pos as u32;
                self.nodes[node_id as usize].first_child = first_child;
                Some(node_id)
            }
            b'"' => {
                self.scan_string()?;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: self.pos as u32,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Scalar,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                Some(node_id)
            }
            b't' => {
                if !self.input[self.pos..].starts_with(b"true") {
                    return None;
                }
                self.pos += 4;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: self.pos as u32,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Scalar,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                Some(node_id)
            }
            b'f' => {
                if !self.input[self.pos..].starts_with(b"false") {
                    return None;
                }
                self.pos += 5;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: self.pos as u32,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Scalar,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                Some(node_id)
            }
            b'n' => {
                if !self.input[self.pos..].starts_with(b"null") {
                    return None;
                }
                self.pos += 4;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: self.pos as u32,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Scalar,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                Some(node_id)
            }
            b'-' | b'0'..=b'9' => {
                self.scan_number()?;
                self.nodes.push(JsonNode {
                    start: val_start as u32,
                    end: self.pos as u32,
                    key_start,
                    key_end,
                    has_key,
                    kind: JsonKind::Scalar,
                    first_child: NO_NODE,
                    next_sibling: NO_NODE,
                });
                Some(node_id)
            }
            _ => None,
        }
    }
}

/// Structural JSON & OpenAPI splitter using a single-pass byte-span arena.
pub struct JsonSplitter {
    pub config: ChunkConfig,
}

impl JsonSplitter {
    #[inline]
    pub fn new(config: ChunkConfig) -> Self {
        Self { config }
    }

    /// Splits JSON bytes into merged, budget-respecting [`ChunkKind::JsonNode`] chunks.
    /// Falls back cleanly to [`TextSplitter`] on malformed JSON or excessive nesting.
    pub fn split(&self, input: &[u8], sizer: &dyn TokenSizer) -> Result<ChunkIndex, ChunkError> {
        validate_input_len(input.len())?;
        let mut out = ChunkIndex::new();
        self.split_into(input, sizer, &mut out);
        Ok(out)
    }

    /// Splits JSON bytes and populates opt-in [`ChunkMeta`] with JSONPath `heading_path`,
    /// `symbol` (leaf key), `parent_symbol` (parent container key), line numbers, and hashes.
    pub fn split_with_metadata(
        &self,
        input: &[u8],
        sizer: &dyn TokenSizer,
    ) -> Result<(ChunkIndex, ChunkMeta), ChunkError> {
        validate_input_len(input.len())?;
        if input.is_empty() {
            return Ok((ChunkIndex::new(), ChunkMeta::new()));
        }

        let mut scanner = JsonScanner::new(input);
        let Some(root_id) = scanner.parse_root() else {
            return TextSplitter::new(false, self.config).split_with_metadata(input, sizer);
        };

        let prepared = PreparedSizer::new(sizer, input);
        let max_tok = self.config.max_tokens.max(1);
        let mut out = ChunkIndex::new();
        let mut meta = ChunkMeta::new();
        let mut intern_map: HashMap<String, u32> = HashMap::new();
        let mut records: Vec<ChunkMetaRecord> = Vec::new();
        let mut path_stack: Vec<u32> = Vec::new();

        emit_json_node(
            input,
            &scanner.nodes,
            root_id,
            max_tok,
            &prepared,
            &mut out,
            Some(EmitMetaCtx {
                meta: &mut meta,
                intern_map: &mut intern_map,
                records: &mut records,
                path_stack: &mut path_stack,
            }),
        );

        let n = out.len();
        compute_line_numbers(input, &out, &mut meta);
        meta.symbol_ids.clear();
        meta.parent_symbol_ids.clear();
        meta.heading_offsets.clear();
        meta.heading_ids.clear();
        meta.symbol_ids.reserve(n);
        meta.parent_symbol_ids.reserve(n);
        meta.heading_offsets.reserve(n + 1);

        for rec in &records {
            meta.symbol_ids.push(rec.symbol.unwrap_or(NO_META));
            meta.parent_symbol_ids
                .push(rec.parent_symbol.unwrap_or(NO_META));
            meta.heading_offsets.push(meta.heading_ids.len() as u32);
            meta.heading_ids.extend_from_slice(&rec.path_keys);
        }
        meta.heading_offsets.push(meta.heading_ids.len() as u32);
        meta.hashes = compute_chunk_hashes(input, &out);

        Ok((out, meta))
    }
}

impl Splitter for JsonSplitter {
    #[inline]
    fn emits_merged(&self) -> bool {
        true
    }

    fn split_into(&self, input: &[u8], sizer: &dyn TokenSizer, out: &mut ChunkIndex) {
        out.clear();
        if input.is_empty() {
            return;
        }
        let mut scanner = JsonScanner::new(input);
        let Some(root_id) = scanner.parse_root() else {
            let fallback = TextSplitter::new(false, self.config);
            let mut raw = ChunkIndex::new();
            fallback.split_into(input, sizer, &mut raw);
            crate::merge::merge_spans(&raw, &self.config, out);
            return;
        };

        let prepared = PreparedSizer::new(sizer, input);
        let max_tok = self.config.max_tokens.max(1);
        emit_json_node(
            input,
            &scanner.nodes,
            root_id,
            max_tok,
            &prepared,
            out,
            None,
        );
    }
}

struct EmitMetaCtx<'m> {
    meta: &'m mut ChunkMeta,
    intern_map: &'m mut HashMap<String, u32>,
    records: &'m mut Vec<ChunkMetaRecord>,
    path_stack: &'m mut Vec<u32>,
}

fn intern_json_key(
    input: &[u8],
    node: &JsonNode,
    meta: &mut ChunkMeta,
    intern_map: &mut HashMap<String, u32>,
) -> Option<u32> {
    if !node.has_key {
        return None;
    }
    let raw = &input[node.key_start as usize..node.key_end as usize];
    let key_str = unescape_json_key(raw);
    Some(meta.intern_with_map(intern_map, key_str.as_ref()))
}

fn unescape_json_key(raw: &[u8]) -> Cow<'_, str> {
    if memchr(b'\\', raw).is_none() {
        return String::from_utf8_lossy(raw);
    }
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == b'\\' && i + 1 < raw.len() {
            match raw[i + 1] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0C'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 5 < raw.len() => {
                    if let Ok(hex) = std::str::from_utf8(&raw[i + 2..i + 6]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                                i += 6;
                                continue;
                            }
                        }
                    }
                    out.push('?');
                    i += 6;
                    continue;
                }
                other => out.push(other as char),
            }
            i += 2;
        } else {
            let start = i;
            while i < raw.len() && raw[i] != b'\\' {
                i += 1;
            }
            out.push_str(&String::from_utf8_lossy(&raw[start..i]));
        }
    }
    Cow::Owned(out)
}

fn emit_json_node(
    input: &[u8],
    nodes: &[JsonNode],
    node_id: u32,
    max_tok: u16,
    prepared: &PreparedSizer<'_>,
    out: &mut ChunkIndex,
    mut meta_ctx: Option<EmitMetaCtx<'_>>,
) {
    let node = nodes[node_id as usize];
    let s = node.start as usize;
    let e = node.end as usize;
    let tok = prepared.count_range(input, s, e);

    if tok <= max_tok {
        out.push(node.start, node.end, tok, ChunkKind::JsonNode);
        if let Some(ctx) = meta_ctx.as_mut() {
            let parent_symbol = ctx.path_stack.last().copied();
            let key_id = intern_json_key(input, &node, ctx.meta, ctx.intern_map);
            let mut path_keys = ctx.path_stack.clone();
            if let Some(k) = key_id {
                path_keys.push(k);
            }
            ctx.records.push(ChunkMetaRecord {
                path_keys,
                symbol: key_id,
                parent_symbol,
            });
        }
        return;
    }

    if node.kind == JsonKind::Scalar || node.first_child == NO_NODE {
        let before = out.len();
        split_oversized_with_budget(input, s, e, max_tok, ChunkKind::JsonNode, prepared, out);
        let added = out.len() - before;
        if let Some(ctx) = meta_ctx.as_mut() {
            let parent_symbol = ctx.path_stack.last().copied();
            let key_id = intern_json_key(input, &node, ctx.meta, ctx.intern_map);
            let mut path_keys = ctx.path_stack.clone();
            if let Some(k) = key_id {
                path_keys.push(k);
            }
            for _ in 0..added {
                ctx.records.push(ChunkMetaRecord {
                    path_keys: path_keys.clone(),
                    symbol: key_id,
                    parent_symbol,
                });
            }
        }
        return;
    }

    // Container exceeds budget: push its key (if any) and coalesce small contiguous siblings.
    let pushed_key = if let Some(ctx) = meta_ctx.as_mut() {
        let key_id = intern_json_key(input, &node, ctx.meta, ctx.intern_map);
        if let Some(k) = key_id {
            ctx.path_stack.push(k);
            true
        } else {
            false
        }
    } else {
        false
    };

    let mut child_id = node.first_child;
    let mut batch_start: Option<u32> = None;
    let mut batch_end: u32 = 0;
    let mut batch_tok: u16 = 0;
    let mut batch_count: usize = 0;
    let mut batch_first_key: Option<u32> = None;

    let flush_batch = |batch_start: &mut Option<u32>,
                       batch_end: u32,
                       batch_tok: u16,
                       batch_count: &mut usize,
                       batch_first_key: &mut Option<u32>,
                       out: &mut ChunkIndex,
                       meta_ctx: &mut Option<EmitMetaCtx<'_>>| {
        if let Some(bs) = batch_start.take() {
            out.push(bs, batch_end, batch_tok, ChunkKind::JsonNode);
            if let Some(ctx) = meta_ctx.as_mut() {
                let parent_symbol = ctx.path_stack.last().copied();
                let mut path_keys = ctx.path_stack.clone();
                if *batch_count == 1 {
                    if let Some(k) = *batch_first_key {
                        path_keys.push(k);
                    }
                }
                ctx.records.push(ChunkMetaRecord {
                    path_keys,
                    symbol: *batch_first_key,
                    parent_symbol,
                });
            }
            *batch_count = 0;
            *batch_first_key = None;
        }
    };

    while child_id != NO_NODE {
        let child = nodes[child_id as usize];
        let cs = child.start as usize;
        let ce = child.end as usize;
        let c_tok = prepared.count_range(input, cs, ce);

        if c_tok > max_tok {
            flush_batch(
                &mut batch_start,
                batch_end,
                batch_tok,
                &mut batch_count,
                &mut batch_first_key,
                out,
                &mut meta_ctx,
            );
            let sub_ctx = meta_ctx.as_mut().map(|ctx| EmitMetaCtx {
                meta: ctx.meta,
                intern_map: ctx.intern_map,
                records: ctx.records,
                path_stack: ctx.path_stack,
            });
            emit_json_node(input, nodes, child_id, max_tok, prepared, out, sub_ctx);
        } else if let Some(bs) = batch_start {
            let combined_tok = prepared.count_range(input, bs as usize, ce);
            if combined_tok <= max_tok {
                batch_end = child.end;
                batch_tok = combined_tok;
                batch_count += 1;
            } else {
                flush_batch(
                    &mut batch_start,
                    batch_end,
                    batch_tok,
                    &mut batch_count,
                    &mut batch_first_key,
                    out,
                    &mut meta_ctx,
                );
                batch_start = Some(child.start);
                batch_end = child.end;
                batch_tok = c_tok;
                batch_count = 1;
                batch_first_key = meta_ctx
                    .as_mut()
                    .and_then(|ctx| intern_json_key(input, &child, ctx.meta, ctx.intern_map));
            }
        } else {
            batch_start = Some(child.start);
            batch_end = child.end;
            batch_tok = c_tok;
            batch_count = 1;
            batch_first_key = meta_ctx
                .as_mut()
                .and_then(|ctx| intern_json_key(input, &child, ctx.meta, ctx.intern_map));
        }

        child_id = child.next_sibling;
    }

    flush_batch(
        &mut batch_start,
        batch_end,
        batch_tok,
        &mut batch_count,
        &mut batch_first_key,
        out,
        &mut meta_ctx,
    );

    if pushed_key {
        if let Some(ctx) = meta_ctx.as_mut() {
            ctx.path_stack.pop();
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
    fn openapi_splits_per_endpoint_with_jsonpath_metadata() {
        let doc = br#"{
  "openapi": "3.1.0",
  "info": { "title": "Items API", "version": "1.0.0" },
  "paths": {
    "/v1/items": {
      "get": { "summary": "List items in the catalog with pagination and filtering support" },
      "post": { "summary": "Create a new catalog item and return the created resource" }
    },
    "/v1/health": {
      "get": { "summary": "Health check endpoint returning service readiness status" }
    }
  }
}"#;
        let cfg = ChunkConfig {
            max_tokens: 30,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = JsonSplitter::new(cfg);
        let (idx, meta) = splitter.split_with_metadata(doc, &ByteDiv4).unwrap();
        assert!(idx.len() >= 4);
        assert!(idx.kinds.iter().all(|&k| k == ChunkKind::JsonNode as u8));

        let post_idx = (0..idx.len())
            .find(|&i| String::from_utf8_lossy(idx.slice(i, doc)).contains("Create a new catalog"))
            .expect("POST /v1/items chunk");
        assert_eq!(
            meta.heading_path(post_idx),
            vec!["paths", "/v1/items", "post"]
        );
        assert_eq!(meta.symbol(post_idx), Some("post"));
        assert_eq!(meta.parent_symbol(post_idx), Some("/v1/items"));
        assert_eq!(meta.hashes().len(), idx.len());
    }

    #[test]
    fn malformed_and_deeply_nested_json_fall_back_safely() {
        let malformed: &[&[u8]] = &[
            b"{unquoted: 1}",
            br#"{"a": [1, 2,"#,
            br#"{"a": 1} trailing"#,
            b"",
            b"not json at all",
        ];
        let splitter = JsonSplitter::new(ChunkConfig::default());
        for case in malformed {
            let (idx, meta) = splitter.split_with_metadata(case, &ByteDiv4).unwrap();
            assert_eq!(idx.len(), meta.len());
        }

        // Exceed MAX_JSON_DEPTH (128).
        let mut deep = "[".repeat(140);
        deep.push('1');
        deep.push_str(&"]".repeat(140));
        let (idx, meta) = splitter
            .split_with_metadata(deep.as_bytes(), &ByteDiv4)
            .unwrap();
        assert!(!idx.is_empty());
        assert_eq!(idx.len(), meta.len());
    }
}
