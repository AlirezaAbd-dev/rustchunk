# Changelog

All notable changes to `rustchunk` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2027-01-01

### Fixed
- **`manylinux_2_28` wheel import error (`undefined symbol: le16toh` / `be16toh`):** Passed `CFLAGS=-D_DEFAULT_SOURCE` for Linux builds in `.github/workflows/release.yml` so `tree-sitter 0.25.10`'s `endian.h` expands `<endian.h>` macros cleanly under glibc 2.28 / `-std=c11`.
- **Release CI wheel smoke test:** Added a post-build native-runner import & AST smoke check (`chunk_offsets(..., mode="python", include_metadata=True)`) in `build-wheels` so an unimportable wheel can never reach PyPI.
- **`x86_64-unknown-linux-musl` Node.js container build:** Replaced `corepack` / `npm install -g pnpm@10` with `npm install -g --force pnpm@10` (avoiding `EEXIST` on `/usr/local/bin/pnpm`) inside `ghcr.io/napi-rs/napi-rs/nodejs-rust:lts-alpine`.

### Documentation
- Added [`docs/node.md`](docs/node.md) and updated `docs/python.md`, `docs/cli.md`, `docs/rust.md`, `docs/architecture.md`, `bindings/python/README.md`, and `README.md` for all `v0.3.x` features (Node.js bindings, `ChunkMeta`, `xxh3` diffing, HTML/JSON/GFM tables, and HuggingFace `tokenizer.json`).

## [0.3.0] - 2027-01-01

### Added
- **Node.js / TypeScript bindings (`bindings/node`, `napi-rs` v3):**
  - Unscoped npm package `rustchunk` with dual CJS (`index.js`) / ESM (`index.mjs`) entrypoints and auto-generated `index.d.ts`.
  - Exports `chunkOffsetsSync`, `chunkTextSync`, `chunkOffsets`, `chunkFiles`, single-pass `chunkFilesText`, and `diffChunks` returning zero-copy `Uint32Array`, `Uint16Array`, `Uint8Array`, and `BigUint64Array` views.
  - Configured 6-target release matrix (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`, `x86_64-apple-darwin`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`) in `.github/workflows/release.yml` with provenance publishing.
  - Next.js / bundler note: add `"rustchunk"` to `serverExternalPackages` in `next.config.ts`.
  - Reproducible Node.js E2E benchmark harness at `benches/e2e/bench_node.mjs`.
- **Opt-in structural metadata (`ChunkMeta` sidecar):**
  - Zero-overhead on the default `ChunkIndex` fast path.
  - 1-based inclusive SIMD line numbers (`line_starts`, `line_ends`).
  - Fence-aware Markdown heading breadcrumbs (`heading_path`).
  - Single-pass `tree-sitter` AST `symbol` and `parent_symbol` extraction across all 11 supported languages (propagating across oversized split symbols).
  - Wired into CLI (`--metadata`), Python (`include_metadata=True`), and Node.js (`includeMetadata: true`).
- **SIMD `xxh3` content hashing & multiset incremental diffing:**
  - Pure-Rust `xxhash-rust` (`xxh3_64`, ~22 GiB/s) producing `ChunkMeta.hashes` and standalone `compute_chunk_hashes` / `hash_bytes`.
  - `ChunkDiff` and `diff_chunks` / `diffChunks` with multiset semantics for duplicate chunk hashes and strict index ordering guarantees.
  - CLI `--metadata` emits 16-char lowercase hex `"hash"` strings to preserve full 64-bit precision in JSON.
- **Header-preserving Markdown tables, HTML, and JSON/OpenAPI splitters (zero new `rustchunk-core` deps):**
  - Marked `ChunkKind` `#[non_exhaustive]` and added `Table = 4`, `HtmlBlock = 5`, and `JsonNode = 6`.
  - GFM Markdown pipe-table detection outside code fences; splits strictly at row boundaries, reserves header token budget on continuation chunks, records `table_header` in `ChunkMeta`, and exposes `materialize_chunk_text` (used automatically by Python `chunk_text` and Node `chunkTextSync` / `chunkFilesText`).
  - Pure-Rust `HtmlSplitter` skipping `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, and comments without bridging merges across skipped elements, with entity-decoded `<h1>`–`<h6>` heading breadcrumbs.
  - Pure-Rust flat-arena `JsonSplitter` using `memchr::memchr2` (`MAX_JSON_DEPTH = 128`) with JSONPath `heading_path`/`symbol`/`parent_symbol` and clean fallback to `TextSplitter` on malformed or deeply nested JSON.
  - Consistent `"html"`/`"htm"` (`.html`/`.htm`) and `"json"`/`"openapi"` (`.json`) routing across CLI, Python, and Node.js.
- **Universal HuggingFace `tokenizer.json` support (`hf-tokenizer` feature):**
  - Added opt-in `tokenizers = { version = "0.23", default-features = false, features = ["fancy-regex"], optional = true }` (`0.23.2`, not in default features) to `rustchunk-token` and enabled in CLI, Python, and Node.js defaults.
  - `HfTokenizerSizer` (`from_file`, `from_bytes`) strips baked-in truncation and padding on load (`with_truncation(None)`, `with_padding(None)`).
  - Bounded 16-entry thread-safe caches (`load_cached_hf_tokenizer_file`, `load_cached_hf_tokenizer_bytes`).
  - Backward-compatible `TokenSizer::prepare_prefix_spans` / `PreparedSizer::PrefixSpans` for exact `O(log T)` token counting on whitespace-stripping tokenizers (WordPiece/Whitespace).
  - CLI `--tokenizer hf` / `--tokenizer-file <PATH>`, Python `tokenizer_path` / `tokenizer_json`, Node.js `tokenizerPath` / `tokenizerJson`.

### Changed
- **Updated MSRV breakdown** (verified empirically in `.github/workflows/ci.yml`):
  - Rust `1.81`: `rustchunk-core` and `rustchunk-token` (default and `bpe` features).
  - Rust `1.90`: `rustchunk-token --all-features` (`hf-tokenizer` via `tokenizers 0.23.2`), `rustchunk-ast`, `rustchunk-cli`, `bindings/python`, and `bindings/node`.

## [0.2.1] - 2027-01-01

### Changed
- **Upgraded `tree-sitter` from `0.24` to `0.25`** (`0.25.10`) and removed the temporary `=0.23.1` pin on `tree-sitter-c-sharp` (now resolves `0.23.5` cleanly with ABI 15 support).
- **Accurate per-crate MSRV (`rust-version`)** verified empirically with `cargo check --lib` / `--bins`:
  - `rustchunk-core` and `rustchunk-token`: `1.81`
  - `rustchunk-ast`, `rustchunk-cli`, and `bindings/python`: `1.90`

### Added
- **`msrv` CI matrix job** in `.github/workflows/ci.yml` checking `1.81.0` (`rustchunk-core`, `rustchunk-token`) and `1.90.0` (`rustchunk-ast`, `rustchunk-cli`).
- **`preflight` release gate** in `.github/workflows/release.yml` running `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets --all-features -- -D warnings` before building wheels, sdist, or CLI binaries.
- Explicit `ChunkKind::AstSymbol` assertions in `ast_split_ts_and_tsx` and `ast_split_go`.

## [0.2.0] - 2027-01-01

### Breaking Changes
- Marked `rustchunk_ast::AstLanguage` as `#[non_exhaustive]` so future language additions remain semver-compatible.

### Added
- **6 new `tree-sitter` AST languages** (bringing total AST support from 5 to 11 languages):
  - `JavaScript` / JSX (`lang-js`, extensions `.js`, `.jsx`, `.mjs`, `.cjs`, aliases `js`, `javascript`, `jsx`)
  - `Java` (`lang-java`, extension `.java`, alias `java`)
  - `C` (`lang-c`, extensions `.c`, `.h`, alias `c`)
  - `C++` (`lang-cpp`, extensions `.cpp`, `.cc`, `.cxx`, `.hpp`, `.hh`, `.hxx`, aliases `cpp`, `c++`, `cxx`)
  - `C#` (`lang-csharp`, extension `.cs`, aliases `cs`, `csharp`, `c#`)
  - `Ruby` (`lang-ruby`, extension `.rb`, aliases `rb`, `ruby`)
- **Feature groups in `rustchunk-ast`**:
  - `lang-core`: `python`, `typescript`/`tsx`, `rust`, `go`
  - `lang-all`: all 11 AST languages (enabled by default)
- **`AstLanguage::from_name(&str)`** helper for ASCII case-insensitive language name/alias lookup (now shared by `bindings/python`).
- **Multilingual sentence-boundary splitting** in `TextSplitter::split_oversized` for oversized `ChunkKind::Plain` prose paragraphs:
  - Supports Latin (`.`, `!`, `?`), Persian/Arabic/Urdu (`؟`, `۔`), and CJK fullwidth (`。`, `！`, `？`) terminators.
  - Supports closing quotes/brackets (`"`, `'`, `)`, `]`, `»`, `”`, `」`, `』`, `）`).
  - Enforces a minimum-progress floor (`boundary >= window.len() / 4`) and validates full UTF-8 sequences via `std::str::from_utf8` + `char_indices`.
  - Preserves decimals (`3.14159`), URLs, and `ChunkKind::CodeBlock` spans.
- **Benchmarks**: Added `rustchunk-ast` Criterion benchmark (`ast_bench.rs`) and oversized multilingual prose microbenchmark in `rustchunk-core` (`chunk_bench.rs`).
- **Tests**: Added `proptest` invariants for oversized multilingual prose (`parallel == sequential`, valid UTF-8, strict progress), unit tests for all 6 new AST languages, Python tests, and CLI integration tests.

### Changed
- `AstLanguage::from_extension` now matches extensions ASCII case-insensitively. Note that `.h` maps to `AstLanguage::C` by default; use `.hpp`, `.hh`, or `.hxx` for C++.
- `bindings/python` delegates language mode parsing directly to `AstLanguage::from_name`.

## [0.1.1] - 2026-12-31

### Added
- Crate-level READMEs, `docs.rs` metadata, and updated PyPI documentation.
- Comprehensive documentation in `docs/` (`python.md`, `cli.md`, `rust.md`, `architecture.md`).

## [0.1.0] - 2026-12-31

### Added
- Initial release of `rustchunk-core`, `rustchunk-token`, `rustchunk-ast`, `rustchunk-cli`, and Python `abi3-py311` bindings (`rustchunk`).
- Structure-of-Arrays (SoA) `ChunkIndex`, hybrid `<= 64 KiB` buffered / `mmap` I/O, SIMD `memchr` splitting, and fence-aware parallel sharding.
- Runtime-dispatched scalar/SWAR/AVX2/NEON `FastSimdEstimator` and optional `OnceLock`-cached `ExactBpeSizer` (`cl100k_base` / `o200k_base`).
- `tree-sitter` AST chunking for Python, TypeScript, TSX, Rust, and Go with per-language reusable parser slots and 2 MiB fallback.
