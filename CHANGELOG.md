# Changelog

All notable changes to `rustchunk` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
