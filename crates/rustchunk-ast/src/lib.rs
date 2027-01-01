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

use rustchunk_core::merge::merge_spans;
use rustchunk_core::metadata::{
    attach_symbol_spans, compute_chunk_hashes, compute_line_numbers, ChunkMeta, SymbolSpan,
};
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{
    validate_input_len, ChunkConfig, ChunkError, ChunkIndex, ChunkKind, PreparedSizer, Splitter,
    TokenSizer,
};
use tree_sitter::{Language, Node, Parser, TreeCursor};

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

    fn parse_tree(&self, input: &[u8]) -> Option<tree_sitter::Tree> {
        let ts_lang = self.lang.ts_language()?;
        let slot = self.lang.slot_index();
        TLS_PARSERS.with(|cell| {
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
        })
    }

    /// Splits `input` and extracts opt-in [`ChunkMeta`] (line numbers, AST `symbol`, and
    /// enclosing `parent_symbol`) from the **same** `tree_sitter::Tree` parse pass.
    pub fn split_with_metadata(
        &self,
        input: &[u8],
        config: &ChunkConfig,
        sizer: &dyn TokenSizer,
    ) -> Result<(ChunkIndex, ChunkMeta), ChunkError> {
        validate_input_len(input.len())?;
        if input.is_empty() {
            return Ok((ChunkIndex::new(), ChunkMeta::new()));
        }

        if input.len() > self.max_ast_bytes {
            let splitter = TextSplitter::new(false, *config);
            return splitter.split_with_metadata(input, sizer);
        }

        let Some(tree) = self.parse_tree(input) else {
            let splitter = TextSplitter::new(false, *config);
            return splitter.split_with_metadata(input, sizer);
        };

        let mut raw = ChunkIndex::new();
        let splitter = AstSplitter::new(self.lang, *config).with_max_ast_bytes(self.max_ast_bytes);
        let prepared = PreparedSizer::new(sizer, input);
        let mut cursor = tree.walk();
        if cursor.goto_first_child() {
            loop {
                splitter.emit_node(&mut cursor, input, &prepared, sizer, &mut raw);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        drop(cursor);

        let mut symbols = Vec::new();
        collect_symbols(self.lang, tree.root_node(), input, None, &mut symbols);
        drop(tree);

        let mut merged = ChunkIndex::new();
        merge_spans(&raw, config, &mut merged);

        let mut meta = ChunkMeta::new();
        compute_line_numbers(input, &merged, &mut meta);
        attach_symbol_spans(&symbols, &merged, &mut meta);
        meta.hashes = compute_chunk_hashes(input, &merged);

        Ok((merged, meta))
    }
}

fn node_text(node: Node<'_>, input: &[u8]) -> Option<String> {
    let s = node.start_byte();
    let e = node.end_byte();
    let slice = input.get(s..e)?;
    let text = std::str::from_utf8(slice).ok()?.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_owned())
    }
}

fn extract_c_cpp_declarator_name(node: Node<'_>, input: &[u8]) -> (Option<String>, Option<String>) {
    match node.kind() {
        "identifier" | "field_identifier" | "type_identifier" => (node_text(node, input), None),
        "qualified_identifier" => {
            let scope = node
                .child_by_field_name("scope")
                .and_then(|n| node_text(n, input));
            let name = node
                .child_by_field_name("name")
                .and_then(|n| extract_c_cpp_declarator_name(n, input).0);
            (name, scope)
        }
        "pointer_declarator"
        | "reference_declarator"
        | "function_declarator"
        | "parenthesized_declarator" => {
            if let Some(inner) = node.child_by_field_name("declarator") {
                return extract_c_cpp_declarator_name(inner, input);
            }
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                let res = extract_c_cpp_declarator_name(child, input);
                if res.0.is_some() {
                    return res;
                }
            }
            (None, None)
        }
        _ => (None, None),
    }
}

fn extract_go_receiver_type(method_node: Node<'_>, input: &[u8]) -> Option<String> {
    let receiver = method_node.child_by_field_name("receiver")?;
    let mut cursor = receiver.walk();
    for param in receiver.named_children(&mut cursor) {
        if let Some(ty) = param.child_by_field_name("type") {
            let raw = node_text(ty, input)?;
            let cleaned = raw.trim_start_matches('*').trim();
            if !cleaned.is_empty() {
                return Some(cleaned.to_owned());
            }
        }
    }
    None
}

fn extract_rust_impl_type(impl_node: Node<'_>, input: &[u8]) -> Option<String> {
    let ty = impl_node.child_by_field_name("type")?;
    let text = node_text(ty, input)?;
    let base = text.split('<').next().unwrap_or(&text).trim();
    if base.is_empty() {
        None
    } else {
        Some(base.to_owned())
    }
}

fn collect_symbols(
    lang: AstLanguage,
    node: Node<'_>,
    input: &[u8],
    parent: Option<&str>,
    out: &mut Vec<SymbolSpan>,
) {
    let kind = node.kind();

    let (sym, is_container, explicit_parent): (Option<String>, bool, Option<String>) =
        match (lang, kind) {
            (AstLanguage::Python, "class_definition") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (AstLanguage::Python, "function_definition") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            (
                AstLanguage::TypeScript | AstLanguage::Tsx | AstLanguage::JavaScript,
                "class_declaration" | "abstract_class_declaration",
            ) => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (
                AstLanguage::TypeScript | AstLanguage::Tsx | AstLanguage::JavaScript,
                "function_declaration"
                | "method_definition"
                | "interface_declaration"
                | "type_alias_declaration",
            ) => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            (
                AstLanguage::TypeScript | AstLanguage::Tsx | AstLanguage::JavaScript,
                "variable_declarator",
            ) => {
                let is_fn_val = node.child_by_field_name("value").map(|v| {
                    matches!(
                        v.kind(),
                        "arrow_function" | "function_expression" | "function"
                    )
                });
                if is_fn_val == Some(true) {
                    (
                        node.child_by_field_name("name")
                            .and_then(|n| node_text(n, input)),
                        false,
                        None,
                    )
                } else {
                    (None, false, None)
                }
            }
            (AstLanguage::Rust, "struct_item" | "enum_item" | "trait_item") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (AstLanguage::Rust, "impl_item") => (extract_rust_impl_type(node, input), true, None),
            (AstLanguage::Rust, "function_item") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            (AstLanguage::Go, "function_declaration" | "type_spec") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            (AstLanguage::Go, "method_declaration") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                extract_go_receiver_type(node, input),
            ),
            (
                AstLanguage::Java,
                "class_declaration"
                | "interface_declaration"
                | "record_declaration"
                | "enum_declaration",
            ) => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (AstLanguage::Java, "method_declaration" | "constructor_declaration") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            (
                AstLanguage::CSharp,
                "class_declaration"
                | "interface_declaration"
                | "struct_declaration"
                | "record_declaration",
            ) => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (AstLanguage::CSharp, "method_declaration" | "constructor_declaration") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            (AstLanguage::C | AstLanguage::Cpp, "struct_specifier" | "class_specifier") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (AstLanguage::C | AstLanguage::Cpp, "function_definition") => {
                if let Some(decl) = node.child_by_field_name("declarator") {
                    let (name, scope) = extract_c_cpp_declarator_name(decl, input);
                    (name, false, scope)
                } else {
                    (None, false, None)
                }
            }
            (AstLanguage::Ruby, "module" | "class") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                true,
                None,
            ),
            (AstLanguage::Ruby, "method" | "singleton_method") => (
                node.child_by_field_name("name")
                    .and_then(|n| node_text(n, input)),
                false,
                None,
            ),
            _ => (None, false, None),
        };

    if is_container {
        if let Some(name) = sym {
            let before = out.len();
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                collect_symbols(lang, child, input, Some(&name), out);
            }
            if out.len() == before {
                out.push(SymbolSpan {
                    start: node.start_byte() as u32,
                    end: node.end_byte() as u32,
                    symbol: name,
                    parent_symbol: parent.map(str::to_owned),
                });
            }
            return;
        }
    } else if let Some(name) = sym {
        let effective_parent = explicit_parent.or_else(|| parent.map(str::to_owned));
        out.push(SymbolSpan {
            start: node.start_byte() as u32,
            end: node.end_byte() as u32,
            symbol: name,
            parent_symbol: effective_parent,
        });
        return;
    }

    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_symbols(lang, child, input, parent, out);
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

        let Some(tree) = self.parse_tree(input) else {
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

    #[cfg(feature = "lang-all")]
    #[test]
    fn ast_metadata_symbols_and_parents_all_11_languages() {
        let cases: Vec<(AstLanguage, &[u8], &str, Option<&str>)> = vec![
            (
                AstLanguage::Python,
                b"class Calc:\n    def add(self, x, y):\n        return x + y\n",
                "add",
                Some("Calc"),
            ),
            (
                AstLanguage::TypeScript,
                b"export const greet = (name: string): string => name;\n",
                "greet",
                None,
            ),
            (
                AstLanguage::Tsx,
                b"export class Panel {\n  render() { return <div />; }\n}\n",
                "render",
                Some("Panel"),
            ),
            (
                AstLanguage::JavaScript,
                b"export const double = (x) => x * 2;\n",
                "double",
                None,
            ),
            (
                AstLanguage::Rust,
                b"impl Math {\n    fn add(&self, a: i32, b: i32) -> i32 { a + b }\n}\n",
                "add",
                Some("Math"),
            ),
            (
                AstLanguage::Go,
                b"package main\nfunc (s *Server) Start() {}\n",
                "Start",
                Some("Server"),
            ),
            (
                AstLanguage::Java,
                b"public class Service {\n    public Service() {}\n}\n",
                "Service",
                Some("Service"),
            ),
            (
                AstLanguage::CSharp,
                b"public class Worker {\n    public void Run() {}\n}\n",
                "Run",
                Some("Worker"),
            ),
            (
                AstLanguage::C,
                b"int *make_ptr(int x) { return 0; }\n",
                "make_ptr",
                None,
            ),
            (
                AstLanguage::Cpp,
                b"class Engine {\npublic:\n    int start() { return 1; }\n};\n",
                "start",
                Some("Engine"),
            ),
            (
                AstLanguage::Ruby,
                b"module App\n  class Bot\n    def greet\n      'hi'\n    end\n  end\nend\n",
                "greet",
                Some("Bot"),
            ),
        ];

        let cfg = ChunkConfig {
            max_tokens: 128,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        for (lang, code, expected_sym, expected_parent) in cases {
            let (idx, meta) = AstSplitter::new(lang, cfg)
                .split_with_metadata(code, &cfg, &ByteDiv4)
                .unwrap();
            assert!(!idx.is_empty(), "no chunks for {lang:?}");
            assert_eq!(meta.len(), idx.len());
            let found = (0..meta.len()).any(|i| {
                meta.symbol(i) == Some(expected_sym) && meta.parent_symbol(i) == expected_parent
            });
            assert!(
                found,
                "for {lang:?}, expected ({expected_sym:?}, {expected_parent:?}), got {:?}",
                (0..meta.len())
                    .map(|i| (meta.symbol(i), meta.parent_symbol(i)))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[cfg(feature = "lang-rust")]
    #[test]
    fn ast_metadata_oversized_method_propagates_symbol_and_parent() {
        let mut code = String::from("impl Big {\n    fn huge(&self) {\n");
        for i in 0..30 {
            code.push_str(&format!("        let x_{i} = {i} + 1;\n"));
        }
        code.push_str("    }\n}\n");

        let cfg = ChunkConfig {
            max_tokens: 24,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let (idx, meta) = AstSplitter::new(AstLanguage::Rust, cfg)
            .split_with_metadata(code.as_bytes(), &cfg, &ByteDiv4)
            .unwrap();
        assert!(idx.len() >= 3, "expected oversized split into >= 3 chunks");
        let huge_count = (0..meta.len())
            .filter(|&i| meta.symbol(i) == Some("huge") && meta.parent_symbol(i) == Some("Big"))
            .count();
        assert!(
            huge_count >= 2,
            "expected symbol 'huge' + parent 'Big' to propagate across sub-chunks"
        );
    }
}
