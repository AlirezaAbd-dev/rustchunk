//! Zero-copy `tree-sitter` AST code chunker for Python, TypeScript, TSX, Rust, and Go.
//!
//! Reuses per-language thread-local `tree_sitter::Parser` slots, emits byte offsets
//! only, falls back to [`rustchunk_core::text::TextSplitter`] when input exceeds
//! [`DEFAULT_MAX_AST_BYTES`] (2 MiB), and leverages [`rustchunk_core::PreparedSizer`]
//! for single-pass exact BPE range queries.
//!
//! # Example
//!
//! ```
//! use rustchunk_ast::{AstLanguage, AstSplitter};
//! use rustchunk_core::{ChunkConfig, ChunkIndex, Splitter, TokenSizer};
//!
//! struct ByteDiv4;
//! impl TokenSizer for ByteDiv4 {
//!     fn count_tokens(&self, slice: &[u8]) -> u16 {
//!         slice.len().div_ceil(4).min(u16::MAX as usize) as u16
//!     }
//! }
//!
//! let code = b"fn alpha() -> i32 { 1 }\n\nfn beta() -> i32 { 2 }\n";
//! let splitter = AstSplitter::new(AstLanguage::Rust, ChunkConfig::default());
//! let mut out = ChunkIndex::new();
//! splitter.split_into(code, &ByteDiv4, &mut out);
//! assert_eq!(out.len(), 2);
//! ```

use std::cell::RefCell;

use rustchunk_core::text::TextSplitter;
use rustchunk_core::{ChunkConfig, ChunkIndex, ChunkKind, PreparedSizer, Splitter, TokenSizer};
use tree_sitter::{Language, Parser, TreeCursor};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AstLanguage {
    Python,
    TypeScript,
    Tsx,
    Rust,
    Go,
}

impl AstLanguage {
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext {
            "py" => Some(Self::Python),
            "ts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "rs" => Some(Self::Rust),
            "go" => Some(Self::Go),
            _ => None,
        }
    }

    #[inline]
    fn slot_index(self) -> usize {
        match self {
            Self::Python => 0,
            Self::TypeScript => 1,
            Self::Tsx => 2,
            Self::Rust => 3,
            Self::Go => 4,
        }
    }

    pub fn ts_language(self) -> Option<Language> {
        match self {
            #[cfg(feature = "lang-python")]
            Self::Python => Some(tree_sitter_python::LANGUAGE.into()),
            #[cfg(feature = "lang-ts")]
            Self::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
            #[cfg(feature = "lang-ts")]
            Self::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
            #[cfg(feature = "lang-rust")]
            Self::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
            #[cfg(feature = "lang-go")]
            Self::Go => Some(tree_sitter_go::LANGUAGE.into()),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

thread_local! {
    static TLS_PARSERS: RefCell<[Option<Parser>; 5]> = const {
        RefCell::new([None, None, None, None, None])
    };
}

/// Default maximum input size parsed with `tree-sitter` before falling back to `TextSplitter`.
pub const DEFAULT_MAX_AST_BYTES: usize = 2 * 1024 * 1024;

/// Zero-copy AST splitter backed by `tree-sitter`.
///
/// Reuses a thread-local `Parser` and traverses the syntax tree via `TreeCursor`,
/// emitting byte offsets only (`start_byte()`..`end_byte()`) without copying node text.
pub struct AstSplitter {
    pub lang: AstLanguage,
    pub config: ChunkConfig,
    pub max_ast_bytes: usize,
}

impl AstSplitter {
    #[inline]
    pub fn new(lang: AstLanguage, config: ChunkConfig) -> Self {
        Self {
            lang,
            config,
            max_ast_bytes: DEFAULT_MAX_AST_BYTES,
        }
    }

    #[inline]
    pub fn with_max_ast_bytes(mut self, max_bytes: usize) -> Self {
        self.max_ast_bytes = max_bytes;
        self
    }

    fn emit_node(
        &self,
        cursor: &mut TreeCursor<'_>,
        input: &[u8],
        prepared: &PreparedSizer<'_>,
        sizer: &dyn TokenSizer,
        out: &mut ChunkIndex,
    ) {
        let node = cursor.node();
        let start = node.start_byte();
        let end = node.end_byte();
        if start >= end {
            return;
        }

        let max_tok = self.config.max_tokens.max(1);
        let tokens = prepared.count_range(input, start, end);

        if tokens <= max_tok {
            debug_assert!(start <= u32::MAX as usize && end <= u32::MAX as usize);
            out.push(start as u32, end as u32, tokens, ChunkKind::AstSymbol);
            return;
        }

        // Node exceeds token budget: recurse into children if any.
        if cursor.goto_first_child() {
            loop {
                self.emit_node(cursor, input, prepared, sizer, out);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
            cursor.goto_parent();
        } else {
            // Leaf node still exceeds budget: delegate subslice to TextSplitter.
            let mut sub = ChunkIndex::new();
            let fallback = TextSplitter::new(false, self.config);
            fallback.split_into(&input[start..end], sizer, &mut sub);
            debug_assert!(start <= u32::MAX as usize);
            out.extend_offset(&sub, start as u32);
        }
    }
}

impl Splitter for AstSplitter {
    fn split_into(&self, input: &[u8], sizer: &dyn TokenSizer, out: &mut ChunkIndex) {
        if input.is_empty() {
            return;
        }

        if input.len() > self.max_ast_bytes {
            TextSplitter::new(false, self.config).split_into(input, sizer, out);
            return;
        }

        let Some(ts_lang) = self.lang.ts_language() else {
            TextSplitter::new(false, self.config).split_into(input, sizer, out);
            return;
        };

        let slot = self.lang.slot_index();
        let parsed = TLS_PARSERS.with(|cell| {
            let mut parsers = cell.borrow_mut();
            let parser = match parsers[slot].as_mut() {
                Some(p) => p,
                None => {
                    let mut p = Parser::new();
                    if p.set_language(&ts_lang).is_err() {
                        return None;
                    }
                    parsers[slot].insert(p)
                }
            };
            parser.parse(input, None)
        });

        let Some(tree) = parsed else {
            TextSplitter::new(false, self.config).split_into(input, sizer, out);
            return;
        };

        let prepared = PreparedSizer::new(sizer, input);
        let mut cursor = tree.walk();
        if cursor.goto_first_child() {
            loop {
                self.emit_node(&mut cursor, input, &prepared, sizer, out);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        drop(cursor);
        drop(tree);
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

    #[cfg(feature = "lang-rust")]
    #[test]
    fn ast_split_rust() {
        let code = b"fn alpha() -> i32 { 1 }\n\nfn beta(x: i32) -> i32 { x + 2 }\n";
        let splitter = AstSplitter::new(AstLanguage::Rust, ChunkConfig::default());
        let mut out = ChunkIndex::new();
        splitter.split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
        assert!(std::str::from_utf8(out.slice(0, code))
            .unwrap()
            .starts_with("fn alpha"));
    }

    #[cfg(feature = "lang-python")]
    #[test]
    fn ast_split_python() {
        let code = b"def foo():\n    return 1\n\ndef bar():\n    return 2\n";
        let splitter = AstSplitter::new(AstLanguage::Python, ChunkConfig::default());
        let mut out = ChunkIndex::new();
        splitter.split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[1]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-ts")]
    #[test]
    fn ast_split_ts_and_tsx() {
        let ts = b"export function hi(): string { return 'ok'; }\nexport const x = 1;\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::TypeScript, ChunkConfig::default())
            .split_into(ts, &ByteDiv4, &mut out);
        assert!(out.len() >= 2);

        let tsx = b"export const App = () => <div>Hello</div>;\n";
        out.clear();
        AstSplitter::new(AstLanguage::Tsx, ChunkConfig::default())
            .split_into(tsx, &ByteDiv4, &mut out);
        assert!(!out.is_empty());
    }

    #[cfg(feature = "lang-go")]
    #[test]
    fn ast_split_go() {
        let code = b"package main\n\nfunc main() {}\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::Go, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert!(out.len() >= 2);
    }

    #[test]
    fn ast_fallback_when_exceeding_max_ast_bytes() {
        let code = b"fn alpha() -> i32 { 1 }\n\nfn beta(x: i32) -> i32 { x + 2 }\n";
        let splitter =
            AstSplitter::new(AstLanguage::Rust, ChunkConfig::default()).with_max_ast_bytes(16);
        let mut out = ChunkIndex::new();
        splitter.split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::Plain);
        assert_eq!(ChunkKind::from(out.kinds[1]), ChunkKind::Plain);
    }
}
