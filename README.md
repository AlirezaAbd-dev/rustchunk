# fastchunk

Zero-copy, AST + SIMD text and source-code chunker written in Rust.

## Architecture

- **Hybrid I/O (`fastchunk-core/src/io.rs`)**: Reads files ≤ 64 KiB into a per-thread reusable buffer; uses `mmap` + `madvise` (`MADV_SEQUENTIAL`, `MADV_WILLNEED`) for larger files. Empty files skip `mmap`.
- **SoA Layout (`ChunkIndex`)**: Stores `starts: Vec<u32>`, `ends: Vec<u32>`, `token_lens: Vec<u16>`, `kinds: Vec<u8>` so span merging scans 32 `u16` token lengths per 64-byte cache line without touching the text buffer.
- **Zero-Regex SIMD Scanning (`TextSplitter`)**: Uses `memchr` newline scanning with backward UTF-8 boundary snapping (`(b & 0xC0) != 0x80`) for safe multilingual (including Persian) slicing.
- **AST Chunking (`fastchunk-ast`)**: Feature-gated `tree-sitter` grammars (`lang-python`, `lang-ts`, `lang-rust`, `lang-go`) with thread-local reusable `Parser` and `TreeCursor` traversal.
- **Token Sizing (`fastchunk-token`)**: `FastSimdEstimator` by default, plus optional `ExactBpeSizer` behind the `bpe` feature (`tiktoken-rs`).

## Workspace Layout

```text
fastchunk/
├── crates/
│   ├── fastchunk-core/
│   ├── fastchunk-ast/
│   ├── fastchunk-token/
│   └── fastchunk-cli/
├── bindings/
│   └── python/          # Excluded from workspace; build via maturin
└── benches/
    └── e2e/
```

## Build, Test & Benchmark

```bash
cargo test --workspace
cargo build --release --workspace
cargo bench -p fastchunk-core
python3 benches/e2e/bench_compare.py
```

## Python Bindings

```bash
cd bindings/python
maturin develop --release
```
