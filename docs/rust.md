# Rust Crates Guide

`rustchunk` is organized as a modular Rust workspace (dual-licensed `MIT OR Apache-2.0`). Per-crate MSRVs are verified empirically in CI: **`1.81`** for `rustchunk-core` and `rustchunk-token` (default & `bpe` features), and **`1.90`** for `rustchunk-token --all-features` (`hf-tokenizer`), `rustchunk-ast` (`tree-sitter 0.25`), and `rustchunk-cli`.

| Crate | Purpose |
| :--- | :--- |
| [`rustchunk-core`](https://crates.io/crates/rustchunk-core) | `ChunkIndex` (SoA), `ChunkMeta` sidecar, `TextSplitter` (incl. header-preserving GFM tables), `HtmlSplitter`, `JsonSplitter`, `merge_spans`, `compute_chunk_hashes` / `diff_chunks`, `materialize_chunk_text`, hybrid I/O, parallel sharding, `PreparedSizer` |
| [`rustchunk-token`](https://crates.io/crates/rustchunk-token) | `FastSimdEstimator` (AVX2/NEON/SWAR), optional cached `ExactBpeSizer` (`cl100k`/`o200k`), and optional cached `HfTokenizerSizer` (`tokenizer.json`) |
| [`rustchunk-ast`](https://crates.io/crates/rustchunk-ast) | Feature-gated `tree-sitter` `AstSplitter` for Python, TypeScript, TSX, Rust, Go, JavaScript, Java, C, C++, C#, and Ruby |
| [`rustchunk-cli`](https://crates.io/crates/rustchunk-cli) | Standalone `rustchunk` CLI binary |

---

## Feature Flags

### `rustchunk-token`
- `default = []` — zero external dependencies beyond `rustchunk-core`.
- `bpe` — enables `rustchunk_token::bpe::ExactBpeSizer` backed by `tiktoken-rs` (`cl100k_base` / `o200k_base`).
- `hf-tokenizer` — enables `rustchunk_token::HfTokenizerSizer` (`from_file`, `from_bytes`, `load_cached_hf_tokenizer_file`, `load_cached_hf_tokenizer_bytes`) backed by `tokenizers 0.23` (`fancy-regex`), automatically stripping baked-in truncation and padding and using `PreparedSizer::PrefixSpans` for gapped token offsets.

### `rustchunk-ast`
- `default = ["lang-all"]`
- Feature groups:
  - `lang-core` — enables `lang-python`, `lang-ts` (TypeScript & TSX), `lang-rust`, and `lang-go`.
  - `lang-all` — enables `lang-core` plus all 6 v0.2.0 languages (`lang-js`, `lang-java`, `lang-c`, `lang-cpp`, `lang-csharp`, `lang-ruby`).
- Individual grammar flags: `lang-python`, `lang-ts`, `lang-rust`, `lang-go`, `lang-js`, `lang-java`, `lang-c`, `lang-cpp`, `lang-csharp`, `lang-ruby`.
- `AstLanguage` is marked `#[non_exhaustive]` as of `0.2.0`. Use `AstLanguage::from_extension` (case-insensitive; `.h` maps to `C`) or `AstLanguage::from_name` for alias lookup.

```toml
# Minimal build with only Rust AST grammar and no BPE vocabulary dependency:
[dependencies]
rustchunk-core = "0.3"
rustchunk-token = "0.3"
rustchunk-ast = { version = "0.3", default-features = false, features = ["lang-rust"] }

# Or pick the smaller 5-language core group:
rustchunk-ast = { version = "0.3", default-features = false, features = ["lang-core"] }
```

---

## Examples

### 1. In-Memory Chunking (`chunk_bytes`)

```rust
use rustchunk_core::{chunk_bytes, text::TextSplitter, ChunkConfig, ChunkIndex};
use rustchunk_token::FastSimdEstimator;

fn main() -> Result<(), rustchunk_core::ChunkError> {
    let input = b"# Title\n\nFast zero-copy chunking with SIMD scanning.\n";
    let cfg = ChunkConfig {
        max_tokens: 512,
        overlap_tokens: 64,
        min_chunk_tokens: 32,
    };
    let splitter = TextSplitter::new(true, cfg);
    let sizer = FastSimdEstimator::new();
    let mut out = ChunkIndex::new();

    chunk_bytes(input, &splitter, &sizer, &cfg, &mut out)?;
    for slice in out.iter_slices(input) {
        let text = std::str::from_utf8(slice).expect("valid UTF-8");
        println!("{text:?}");
    }
    Ok(())
}
```

### 2. Zero-Copy Buffer Reuse Across Files (`chunk_file` & `chunk_files_parallel`)

```rust
use std::path::{Path, PathBuf};
use rustchunk_ast::{AstLanguage, AstSplitter};
use rustchunk_core::parallel::chunk_files_parallel;
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{ChunkConfig, Splitter};
use rustchunk_token::FastSimdEstimator;

let paths: Vec<PathBuf> = vec!["README.md".into(), "src/lib.rs".into()];
let cfg = ChunkConfig::default();
let sizer = FastSimdEstimator::new();

let results = chunk_files_parallel(&paths, &sizer, &cfg, true, |path: &Path| {
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        if let Some(lang) = AstLanguage::from_extension(ext) {
            return Box::new(AstSplitter::new(lang, cfg));
        }
        if ext.eq_ignore_ascii_case("md") {
            return Box::new(TextSplitter::new(true, cfg));
        }
    }
    Box::new(TextSplitter::new(false, cfg))
});

for res in results {
    let file = res.expect("chunk file");
    println!("{}: {} bytes -> {} chunks", file.path.display(), file.bytes, file.chunks);
}
```

### 3. Exact BPE Token Sizing (`bpe` feature)

`ExactBpeSizer` caches vocabularies behind `OnceLock` and implements `prepare_prefix_offsets` so every file is BPE-encoded **once** and queried in $O(\log T)$ via `PreparedSizer`.

```rust
use rustchunk_core::{chunk_bytes, text::TextSplitter, ChunkConfig, ChunkIndex};
use rustchunk_token::bpe::ExactBpeSizer;

let sizer = ExactBpeSizer::cl100k().expect("load cl100k_base");
let cfg = ChunkConfig::default();
let splitter = TextSplitter::new(true, cfg);
let mut out = ChunkIndex::new();
chunk_bytes(b"# Hello\n\nExact BPE sizing.\n", &splitter, &sizer, &cfg, &mut out).unwrap();
```

### 4. Custom `TokenSizer`

Implement `TokenSizer` (must be `Sync`) to plug in any Hugging Face tokenizer, character counter, or model-specific heuristic:

```rust
use rustchunk_core::TokenSizer;

struct CharCount;

impl TokenSizer for CharCount {
    fn count_tokens(&self, slice: &[u8]) -> u16 {
        slice.len().div_ceil(4).min(u16::MAX as usize) as u16
    }
}
```
