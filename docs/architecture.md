# Architecture

`rustchunk` is engineered around **cache density**, **zero-copy byte offsets**, **predictable memory usage**, and **strict invariants** verified by `proptest` across x86_64, ARM64, macOS, and Windows.

---

## 1. Structure-of-Arrays (`ChunkIndex`)

Instead of `Vec<Chunk>` (which interleaves offsets, token counts, and metadata), `ChunkIndex` stores four contiguous columns:

```rust
pub struct ChunkIndex {
    pub starts: Vec<u32>,
    pub ends: Vec<u32>,
    pub token_lens: Vec<u16>,
    pub kinds: Vec<u8>,
}
```

- Packing `token_lens` as contiguous `u16` values fits **32 entries per 64-byte cache line**.
- `merge_spans` scans `token_lens` sequentially without ever touching the input text buffer.
- Callers pass `out: &mut ChunkIndex` and reuse allocations across documents and files.
- All public entry points validate `input.len() <= u32::MAX` (`ChunkError::InputTooLarge`).

---

## 2. Hybrid I/O (`rustchunk-core/src/io.rs`)

- **Empty files (`0` bytes):** Return an empty borrowed slice without calling `mmap` (avoids `EINVAL` on Unix).
- **Small files (`<= 64 KiB`):** Read directly into a per-worker `ReusableBuffer` to avoid `mmap` page-fault and TLB shootdown overhead.
- **Large files (`> 64 KiB`):** Memory-mapped via `memmap2` with `MADV_SEQUENTIAL` and `MADV_WILLNEED` hints on Unix.

---

## 3. Fence-Aware SIMD Parallel Sharding (`parallel.rs`)

- **File-level parallelism (`chunk_files_parallel`):** Never shards individual files across threads. Each worker processes whole files with its own reusable buffer and `ChunkIndex` pair so stateful AST and Markdown fence parsers always see complete files.
- **Intra-file parallelism (`chunk_large_slice_parallel`):** Restricted at compile time to `&TextSplitter` for buffers `>= 4 MiB`:
  1. Uses SIMD `memchr::memmem::find_iter` to find only candidate fence marker lines (```` ``` ```` and `~~~`) and pairs them into non-overlapping `[open_start, close_end)` byte ranges.
  2. Binary-searches those ranges at each shard target, jumping past any open fence, then scans locally to the next safe Markdown/paragraph boundary.
  3. Runs `TextSplitter::split_atomic` across shards in parallel via Rayon.
  4. Concatenates offsets in order and executes `merge_spans` **once sequentially**, guaranteeing **exact bit-for-bit equivalence** with single-threaded execution (verified by a 256-case adversarial Markdown `proptest` and a > 4 MiB fence-spanning test).

---

## 4. Branchless SWAR + Runtime-Dispatched SIMD Token Sizing

`FastSimdEstimator` (`rustchunk-token`) computes a deterministic, bit-exact count across all architectures without requiring `-C target-cpu=native`:

- **`x86_64` AVX2** (32 B/iter, runtime-dispatched via `is_x86_feature_detected!("avx2")`)
- **`aarch64` NEON** (16 B/iter, verified in CI on `ubuntu-24.04-arm` and `macos-latest`)
- **64-bit SWAR fallback** (8 B/iter, portable branchless bitmasks + `count_ones()`)
- **Scalar reference & tail** (handles remainder bytes and anchors `proptest` equivalence)

Unified formula across all backends (with `prev_ended_alnum` carry propagated across lane boundaries):
- `is_utf8_lead`: `(b & 0xC0) == 0xC0`
- `is_ascii_alnum`: `0-9`, `A-Z`, `a-z`, `_`
- `is_ascii_punct`: `0x21..=0x7E` and not `is_ascii_alnum`
- `alnum_word_starts`: `alnum_mask & !((alnum_mask << 1) | prev_ended_alnum)`
- `tokens = ((alnum_bytes + 3 * alnum_word_starts) / 4) + punct_bytes + ceil(utf8_lead_bytes / 2)` (saturated to `u16::MAX`).

Throughput on 1 MiB inputs (Criterion `--quick`): **7.02–7.25 GiB/s**.

---

## 5. Single-Pass `PreparedSizer` (Zero Quadratic BPE)

`TokenSizer::prepare_prefix_offsets` and `TokenSizer::prepare_prefix_spans` are object-safe hooks:
- `FastSimdEstimator` returns `None` (`PreparedSizer::Direct` — zero allocation).
- `ExactBpeSizer` (`OnceLock`-cached `cl100k_base` / `o200k_base`) returns `PrefixOffsets(Vec<u32>)` for contiguous tokens and answers `count_range(start, end)` in **$O(\log T)$** via `partition_point`.
- `HfTokenizerSizer` (`tokenizers 0.23`, pure-Rust `fancy-regex`) returns `PrefixSpans(starts, ends)` so whitespace-stripping models (e.g., WordPiece/Whitespace) answer `count_range(start, end)` exactly even when gaps exist between consecutive token byte offsets.

---

## 6. Opt-In `ChunkMeta` Sidecar & `xxh3` Incremental Diffing

- Kept completely separate from `ChunkIndex` so the default fast path pays **zero** memory or CPU overhead.
- Uses an interned string arena (`strings`), CSR-encoded `heading_offsets`/`heading_ids`, `symbol_ids`/`parent_symbol_ids`, `table_header_ids` (sentinel `NO_META = u32::MAX`), 1-based inclusive SIMD `memchr_iter(b'\n')` line numbers, and `xxhash_rust::xxh3::xxh3_64` content hashes (`~22 GiB/s`).
- `diff_chunks(old_hashes, new_hashes)` uses a `HashMap<u64, VecDeque<u32>>` for multiset-exact duplicate handling and guarantees sorted `added`, `removed`, and `unchanged_new` index columns.

---

## 7. HTML, JSON/OpenAPI, and Header-Preserving Markdown Tables

- **GFM tables (`text.rs`):** Detects pipe tables outside code fences, emits `ChunkKind::Table`, prevents `merge_spans` from merging across table boundaries, reserves header token cost on continuation chunks, and populates `table_header_ids` for `materialize_chunk_text`.
- **HTML (`html.rs`):** Single-pass pure-Rust scanner skipping `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, and comments without bridging merges across skipped boundaries; emits `ChunkKind::HtmlBlock` with entity-decoded `<h1>`–`<h6>` breadcrumbs.
- **JSON / OpenAPI (`json.rs`):** Flat-arena byte-span scanner using `memchr::memchr2` (no DOM allocation, `MAX_JSON_DEPTH = 128`); emits `ChunkKind::JsonNode` with JSONPath `heading_path`, `symbol`, and `parent_symbol`, falling back cleanly to `TextSplitter` on malformed/deep JSON.

---

## 8. Zero-Copy Bindings: Python (PEP 3118) & Node.js (`napi-rs` v3)

- **Python (`abi3-py311`):** `BufferView` exposes read-only contiguous 1D typed memory (`"I\0"`, `"H\0"`, `"B\0"`, `"Q\0"` for `u64` hashes) holding an `Arc` to `ChunkIndex`, `ChunkMeta`, or `ChunkDiff`. `chunk_text` and `chunk_text_bytes` build lists directly via `ffi::PyList_New` + `ffi::PyList_SetItem`.
- **Node.js / TypeScript (`napi-rs` v3):** Exposes `Uint32Array`, `Uint16Array`, `Uint8Array`, and `BigUint64Array` backed directly by Rust `Vec` allocations, dual CJS/ESM entrypoints with `index.d.ts`, and single-pass `chunkFilesText` to avoid double disk I/O.

---

## 7. Multilingual Sentence-Boundary Splitting & 11-Slot AST Parser Cache

- **`TextSplitter::split_oversized` (`rustchunk-core/src/text.rs`):** When a `ChunkKind::Plain` paragraph exceeds `max_tokens`, the fallback cut order inside `window = &input[pos..cut]` is:
  1. Last newline (`memchr::memrchr(b'\n', window)`)
  2. Last multilingual sentence boundary (`find_last_sentence_boundary(window)`), supporting Latin (`.`, `!`, `?`), Persian/Arabic/Urdu (`؟`, `۔`), and CJK fullwidth (`。`, `！`, `？`) terminators plus closing quotes/brackets (`"`, `'`, `)`, `]`, `»`, `”`, `」`, `』`, `）`). Requires trailing ASCII whitespace for Latin/Persian/Arabic (preserving decimals and URLs), validates full UTF-8 via `std::str::from_utf8` + `char_indices`, and enforces a minimum-progress floor (`boundary >= window.len() / 4`).
  3. Last ASCII space (`memchr::memrchr(b' ', window)`)
  4. UTF-8 floor boundary (`floor_utf8_boundary(input, cut)`)
- **`AstSplitter` (`rustchunk-ast/src/lib.rs`):** Reuses an 11-slot thread-local `[Option<Parser>; AstLanguage::COUNT]` array covering Python, TypeScript, TSX, Rust, Go, JavaScript/JSX, Java, C, C++, C#, and Ruby, with `lang-core` (5 languages) and `lang-all` (11 languages, default) feature groups.

---

## 8. Reproducing Benchmarks

```bash
# Rust microbenchmarks
cargo bench -p rustchunk-core --bench chunk_bench -- --quick
cargo bench -p rustchunk-token --bench token_bench -- --quick
cargo bench -p rustchunk-ast --bench ast_bench -- --quick

# E2E Python competitor suite (isolated subprocesses, /usr/bin/time -f %M RSS)
pip install -r benches/e2e/requirements.txt
python benches/e2e/bench_compare.py

# E2E Node.js suite (isolated subprocesses, /usr/bin/time -f %M RSS)
pnpm --dir bindings/node run build
node benches/e2e/bench_node.mjs
```
