//! Zero-copy `tree-sitter` AST code chunker for Python, TypeScript, TSX, Rust, Go,
//! JavaScript, Java, C, C++, C#, and Ruby.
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

#[non_exhaustive]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AstLanguage {
    Python,
    TypeScript,
    Tsx,
    Rust,
    Go,
    JavaScript,
    Java,
    C,
    Cpp,
    CSharp,
    Ruby,
}

impl AstLanguage {
    pub(crate) const COUNT: usize = 11;

    /// Matches a file extension ASCII case-insensitively.
    ///
    /// Note: `.h` maps to [`AstLanguage::C`] by default; use `.hpp`, `.hh`, or `.hxx` for C++.
    pub fn from_extension(ext: &str) -> Option<Self> {
        let lower = ext.to_ascii_lowercase();
        match lower.as_str() {
            "py" => Some(Self::Python),
            "ts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "rs" => Some(Self::Rust),
            "go" => Some(Self::Go),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "java" => Some(Self::Java),
            "c" | "h" => Some(Self::C),
            "cpp" | "cc" | "cxx" | "hpp" | "hh" | "hxx" => Some(Self::Cpp),
            "cs" => Some(Self::CSharp),
            "rb" => Some(Self::Ruby),
            _ => None,
        }
    }

    /// Matches a language name or common alias ASCII case-insensitively.
    pub fn from_name(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        match lower.as_str() {
            "python" | "py" => Some(Self::Python),
            "ts" | "typescript" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "rust" | "rs" => Some(Self::Rust),
            "go" => Some(Self::Go),
            "js" | "javascript" | "jsx" => Some(Self::JavaScript),
            "java" => Some(Self::Java),
            "c" => Some(Self::C),
            "cpp" | "c++" | "cxx" => Some(Self::Cpp),
            "cs" | "csharp" | "c#" => Some(Self::CSharp),
            "rb" | "ruby" => Some(Self::Ruby),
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
            Self::JavaScript => 5,
            Self::Java => 6,
            Self::C => 7,
            Self::Cpp => 8,
            Self::CSharp => 9,
            Self::Ruby => 10,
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
            #[cfg(feature = "lang-js")]
            Self::JavaScript => Some(tree_sitter_javascript::LANGUAGE.into()),
            #[cfg(feature = "lang-java")]
            Self::Java => Some(tree_sitter_java::LANGUAGE.into()),
            #[cfg(feature = "lang-c")]
            Self::C => Some(tree_sitter_c::LANGUAGE.into()),
            #[cfg(feature = "lang-cpp")]
            Self::Cpp => Some(tree_sitter_cpp::LANGUAGE.into()),
            #[cfg(feature = "lang-csharp")]
            Self::CSharp => Some(tree_sitter_c_sharp::LANGUAGE.into()),
            #[cfg(feature = "lang-ruby")]
            Self::Ruby => Some(tree_sitter_ruby::LANGUAGE.into()),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

thread_local! {
    static TLS_PARSERS: RefCell<[Option<Parser>; AstLanguage::COUNT]> = const {
        RefCell::new([const { None }; AstLanguage::COUNT])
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
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);

        let tsx = b"export const App = () => <div>Hello</div>;\n";
        out.clear();
        AstSplitter::new(AstLanguage::Tsx, ChunkConfig::default())
            .split_into(tsx, &ByteDiv4, &mut out);
        assert!(!out.is_empty());
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-go")]
    #[test]
    fn ast_split_go() {
        let code = b"package main\n\nfunc main() {}\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::Go, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert!(out.len() >= 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-js")]
    #[test]
    fn ast_split_javascript() {
        let code =
            b"export function greet(name) { return name; }\nexport const app = () => <div />;\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::JavaScript, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert!(out.len() >= 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-java")]
    #[test]
    fn ast_split_java() {
        let code = b"public class Alpha {}\n\npublic class Beta {}\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::Java, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-c")]
    #[test]
    fn ast_split_c() {
        let code =
            b"int add(int a, int b) { return a + b; }\n\nint sub(int a, int b) { return a - b; }\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::C, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-cpp")]
    #[test]
    fn ast_split_cpp() {
        let code = b"namespace math { int add(int a, int b) { return a + b; } }\n\nclass Box {};\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::Cpp, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert!(out.len() >= 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-csharp")]
    #[test]
    fn ast_split_csharp() {
        let code = b"public class Foo { public int X() => 1; }\n\npublic class Bar {}\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::CSharp, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[cfg(feature = "lang-ruby")]
    #[test]
    fn ast_split_ruby() {
        let code = b"def alpha\n  1\nend\n\ndef beta\n  2\nend\n";
        let mut out = ChunkIndex::new();
        AstSplitter::new(AstLanguage::Ruby, ChunkConfig::default())
            .split_into(code, &ByteDiv4, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(ChunkKind::from(out.kinds[0]), ChunkKind::AstSymbol);
    }

    #[test]
    fn from_extension_and_name_all_languages() {
        assert_eq!(AstLanguage::from_extension("PY"), Some(AstLanguage::Python));
        assert_eq!(
            AstLanguage::from_extension("js"),
            Some(AstLanguage::JavaScript)
        );
        assert_eq!(
            AstLanguage::from_extension("JSX"),
            Some(AstLanguage::JavaScript)
        );
        assert_eq!(
            AstLanguage::from_extension("mjs"),
            Some(AstLanguage::JavaScript)
        );
        assert_eq!(
            AstLanguage::from_extension("cjs"),
            Some(AstLanguage::JavaScript)
        );
        assert_eq!(AstLanguage::from_extension("java"), Some(AstLanguage::Java));
        assert_eq!(AstLanguage::from_extension("c"), Some(AstLanguage::C));
        assert_eq!(AstLanguage::from_extension("h"), Some(AstLanguage::C));
        assert_eq!(AstLanguage::from_extension("cpp"), Some(AstLanguage::Cpp));
        assert_eq!(AstLanguage::from_extension("hpp"), Some(AstLanguage::Cpp));
        assert_eq!(AstLanguage::from_extension("cs"), Some(AstLanguage::CSharp));
        assert_eq!(AstLanguage::from_extension("rb"), Some(AstLanguage::Ruby));

        assert_eq!(
            AstLanguage::from_name("JavaScript"),
            Some(AstLanguage::JavaScript)
        );
        assert_eq!(AstLanguage::from_name("c++"), Some(AstLanguage::Cpp));
        assert_eq!(AstLanguage::from_name("c#"), Some(AstLanguage::CSharp));
        assert_eq!(AstLanguage::from_name("csharp"), Some(AstLanguage::CSharp));
        assert_eq!(AstLanguage::from_name("ruby"), Some(AstLanguage::Ruby));
        assert_eq!(AstLanguage::from_name("unknown"), None);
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
