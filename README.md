# rustchunk

[![CI](https://github.com/AlirezaAbd-dev/rustchunk/actions/workflows/ci.yml/badge.svg)](https://github.com/AlirezaAbd-dev/rustchunk/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rustchunk.svg)](https://pypi.org/project/rustchunk/)
[![npm](https://img.shields.io/npm/v/rustchunk.svg)](https://www.npmjs.com/package/rustchunk)
[![crates.io](https://img.shields.io/crates/v/rustchunk-core.svg)](https://crates.io/crates/rustchunk-core)
[![MSRV](https://img.shields.io/badge/MSRV-1.81%20(core)%20%7C%201.90%20(full)-orange.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Structure-aware, token-budgeted text, Markdown, HTML, JSON/OpenAPI, and AST code chunker written in Rust.
Zero-copy **Python** (`abi3-py311`) and **Node.js / TypeScript** (`napi-rs` v3) bindings, runtime-dispatched AVX2/NEON/SWAR token estimation, optional cached `cl100k_base` / `o200k_base` BPE sizing, and universal HuggingFace `tokenizer.json` support.

## What is `rustchunk`?

When building **RAG (Retrieval-Augmented Generation)** pipelines, search indexes, or AI coding tools, large documents and repositories must be split into token-sized chunks before embedding or sending to an LLM. Naive character splitting breaks mid-sentence, corrupts multibyte UTF-8 scripts (like Persian, Arabic, CJK, or emoji), cuts inside fenced code blocks or functions, and bottlenecks on Python regex overhead.

`rustchunk` solves this in Rust while feeling native in Python:
- **Structure-aware:** Keeps Markdown headings, fenced code blocks (```` ``` ```` / `~~~`), header-preserving GFM Markdown tables (`ChunkKind::Table`), semantic HTML blocks (`<script>`/`<style>`/comments skipped), JSON/OpenAPI structural nodes (`heading_path` JSONPath breadcrumbs), multilingual prose sentences (Latin `.`/`!`/`?`, Persian/Arabic `؟`/`۔`, CJK `。`/`！`/`？`), and 11-language source-code AST nodes (`Python`, `TypeScript`, `TSX`, `Rust`, `Go`, `JavaScript`/JSX, `Java`, `C`, `C++`, `C#`, `Ruby`) intact.
- **Zero-copy & cache-dense:** Returns byte-offset SoA arrays (`starts`, `ends`, `token_lens`, `kinds`) exposed directly to Python `memoryview` / `numpy.asarray` and Node.js `Uint32Array` / `Uint16Array` / `Uint8Array` / `BigUint64Array` with zero string copies.
- **Opt-in structural metadata & incremental diffing:** Request 1-based line numbers, Markdown/HTML/JSON heading breadcrumbs, AST `symbol`/`parent_symbol`, repeated `table_header`, and SIMD `xxh3` content hashes (`~22 GiB/s`) with multiset-exact `diff_chunks` / `diffChunks`.
- **Accurate token budgets:** Ships a ~7 GiB/s branchless AVX2/NEON/SWAR heuristic estimator, optional cached `tiktoken` (`cl100k_base` / `o200k_base`) sizing, and universal HuggingFace `tokenizer.json` support (`HfTokenizerSizer`, automatically stripping baked-in truncation/padding).

## Documentation

| Guide | Contents |
| :--- | :--- |
| [**Python Guide**](docs/python.md) | `pip install rustchunk`, API comparison, metadata, `diff_chunks`, HTML/JSON/tables, HF tokenizers |
| [**Node.js / TypeScript Guide**](docs/node.md) | `npm install rustchunk`, CJS/ESM + `index.d.ts`, `chunkFilesFlat`, `chunkFilesText`, `diffChunks`, Next.js config |
| [**CLI Guide**](docs/cli.md) | `cargo install rustchunk-cli`, prebuilt binaries, flags, `--metadata`, `--tokenizer-file`, `jsonl` schemas |
| [**Rust Crates Guide**](docs/rust.md) | Crate layout, feature flags, `HtmlSplitter`, `JsonSplitter`, `ChunkMeta`, `HfTokenizerSizer`, MSRV |
| [**Architecture**](docs/architecture.md) | SoA `ChunkIndex`, `ChunkMeta` sidecar, `xxh3` hashing, HTML/JSON/table splitters, `PrefixSpans`, PEP 3118 & N-API |
| [**Changelog**](CHANGELOG.md) | Release notes for `0.3.1`, `0.3.0`, `0.2.1`, `0.2.0`, `0.1.1`, and `0.1.0` |

## Benchmarks

**Environment:** Linux 7.0.0 x86_64 (12 logical cores), Python 3.14.4, `rustchunk 0.2.0`, `chonkie 2.0.0`, `langchain-text-splitters 1.2.0`, `tiktoken 0.14.0`, `numpy 2.6.0`. Each engine runs in a freshly spawned subprocess (1 warmup + 5 timed iterations); Peak RSS is measured via `/usr/bin/time -f %M`.

### Corpus A — Multilingual Markdown (~20 MiB, English + Persian UTF-8, in-memory)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rustchunk:offsets:heuristic:md` | **14.44** | **1385.02** | **886.5x** | 16410 | **48.6** |
| `rustchunk:bytes:heuristic:md` | 35.60 | 561.82 | 359.6x | 16410 | 68.7 |
| `chonkie:recursive:char:md` | 40.25 | 496.85 | 318.0x | 8951 | 98.9 |
| `rustchunk:text:heuristic:md` | 48.56 | 411.89 | 263.6x | 16410 | 138.2 |
| `langchain:md:char:md` | 126.32 | 158.33 | 101.3x | 9846 | 163.5 |
| `rustchunk:offsets:cl100k:md` | 943.17 | 21.20 | 13.6x | 13426 | 119.8 |
| `rustchunk:text:cl100k:md` | 988.12 | 20.24 | 13.0x | 13426 | 209.9 |
| `langchain:md:cl100k:md` | 12800.56 | 1.56 | 1.0x | 13426 | 234.4 |

### Corpus B — Multi-Language Code (36 × ~280 KiB ≈ 10 MiB, 9 languages, in-memory)

Covers Python, TypeScript, Rust, Go, JavaScript, Java, C, C++, and C# (Ruby is omitted from Corpus B because `chonkie 2.0.0` does not support `language="ruby"`).

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rustchunk:text_mode:heuristic:code` *(non-AST)* | **18.28** | **547.03** | **81.7x** | 9700 | **31.4** |
| `langchain:lang:char:code` *(regex, non-AST)* | 190.29 | 52.56 | 7.8x | 5860 | 62.4 |
| `chonkie:code:char:code` *(non-tree-sitter)* | 244.65 | 40.88 | 6.1x | 5264 | 33.4 |
| `rustchunk:ast:heuristic:code` *(real tree-sitter AST)* | 717.89 | 13.93 | 2.1x | 9700 | 232.1 |
| `rustchunk:ast:cl100k:code` *(real tree-sitter + cl100k)* | 1493.22 | 6.70 | 1.0x | 8664 | 270.5 |

### Corpus C — Many Small Files (5,000 × ~4 KiB ≈ 20 MiB, disk I/O)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rustchunk:files:heuristic:small` | **17.08** | **1139.12** | **42.6x** | 15000 | **24.7** |
| `langchain:files:char:small` | 686.56 | 28.34 | 1.1x | 10000 | 51.7 |
| `rustchunk:files:cl100k:small` | 727.65 | 26.74 | 1.0x | 15000 | 53.9 |

> **Notes:**
> 1. On Corpus A, `rustchunk` emits more chunks than char-based splitters because its SIMD/SWAR estimator accounts for multibyte UTF-8 (e.g., Persian) token density, closely matching `cl100k_base` BPE counts.
> 2. On Corpus B, `chonkie 2.0.0`'s `CodeChunker` does not invoke `tree-sitter` (non-AST), so both apples-to-apples non-AST (`547.03 MiB/s`) and true `tree-sitter` AST (`13.93 MiB/s`, `717.89 ms` across 9 languages with per-language reusable `Parser` slots) numbers are reported transparently.
> 3. Rust Criterion microbenchmark for oversized multilingual prose (`en` + `fa` + `cjk` sentence-boundary splitting): **664.27 MiB/s**.

Reproduce all Python tables:

```bash
pip install -r benches/e2e/requirements.txt
python benches/e2e/bench_compare.py
```

### Node.js / TypeScript E2E Benchmarks

**Environment:** Node `v22.21.1`, Linux x64 (16 cores), `rustchunk` (`perf/v0.3.2`, `napi-rs` v3). Each engine runs in an isolated subprocess (1 warmup + 5 timed iterations); Peak RSS via `/usr/bin/time -f %M`. In-memory corpora and path lists are preloaded outside the timed loop.

#### Corpus A — Multilingual Markdown (in-memory, 20.0 MiB)

| Engine | Median (ms) | Throughput (MiB/s) | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| `rustchunk:chunkOffsetsSync (Buffer, zero-copy)` | **5.71** | **3,499.76** | 16410 | **116.5** |
| `rustchunk:chunkOffsetsSync (string, UTF-16→UTF-8)` | 24.27 | 824.21 | 16410 | 136.6 |
| `rustchunk:chunkOffsetsSync (Buffer + metadata)` | 22.74 | 879.38 | 16410 | 135.4 |
| `rustchunk:chunkTextSync (Buffer)` | 68.42 | 292.30 | 16410 | 391.7 |
| `js:recursive:char:md (baseline)` | 1.22 | 16,348.57 | 10549 | 114.8 |

#### Corpus B — 5,000 Small Files (disk I/O, 19.3 MiB)

| Engine | Median (ms) | Throughput (MiB/s) | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| `rustchunk:chunkFilesFlat (packed CSR)` | **5.73** | **3,363.02** | 15000 | **119.9** |
| `rustchunk:chunkFiles (subarray views)` | 6.56 | 2,937.13 | 15000 | 140.8 |
| `js:fs+recursive:char (baseline)` | 12.31 | 1,566.12 | 15000 | 121.7 |
| `rustchunk:chunkFilesText (single-pass + meta)` | 33.21 | 580.38 | 15000 | 337.0 |

#### Corpus C — Multi-Language Code (9 languages, 9.8 MiB)

| Engine | Median (ms) | Throughput (MiB/s) | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| `rustchunk:chunkFiles (text mode, non-AST)` | **1.12** | **8,808.17** | 9656 | **112.3** |
| `rustchunk:chunkFiles (tree-sitter AST + meta)` | 257.80 | 38.19 | 9656 | 389.5 |

> **Node.js performance notes:**
> 1. Pass `Buffer` or `Uint8Array` to `chunkOffsetsSync` / `chunkTextSync` for the **zero-copy fast path** (`5.71 ms` / `3,499.76 MiB/s`, **4.25× faster** than passing a JS `string`, which forces a V8 UTF-16 → UTF-8 transcode and copy on every call).
> 2. Use `chunkFilesFlat` for large multi-file batches (`5.73 ms` / `3,363.02 MiB/s` on 5,000 files via packed CSR TypedArrays — **4.66× faster** than per-file N-API marshaling). `chunkFiles` wraps the same packed transfer with lightweight `.subarray()` views (`6.56 ms`).
> 3. The Node.js tables above were measured on a separate 16-core Linux x64 / Node `v22.21.1` host from the Python tables above (12-core Linux x64 / Python `3.14.4`).

Reproduce Node.js tables:

```bash
pnpm --dir bindings/node run build
node benches/e2e/bench_node.mjs
```

## Quickstart

### Node.js / TypeScript

```bash
npm install rustchunk
```

```ts
import { chunkOffsetsSync, chunkFilesText, diffChunks } from "rustchunk";

const buf = Buffer.from("# Title\n\nFast zero-copy chunking with SIMD scanning.\n");
const res = chunkOffsetsSync(buf, {
  maxTokens: 512,
  overlap: 64,
  mode: "markdown", // "text" | "markdown" | "html" | "json" | "openapi" | "python" | ...
  tokenizer: "heuristic", // "heuristic" | "cl100k" | "o200k" | "hf"
  includeMetadata: true,
});

// Zero-copy TypedArray views + opt-in metadata
console.log(res.starts, res.ends, res.tokenLens, res.kinds);
console.log(res.lineStarts, res.lineEnds, res.hashes, res.headingPaths, res.tableHeaders);

// Multiset-exact incremental diffing
const diff = diffChunks(res.hashes!, res.hashes!);

// Single-pass async file chunking with a HuggingFace tokenizer.json
// (use `chunkFilesFlat` for packed CSR TypedArrays with zero per-file object allocation)
const files = await chunkFilesText(["./docs/guide.md"], {
  mode: "auto",
  tokenizerPath: "./tokenizer.json",
  includeMetadata: true,
});
```

> **Next.js / bundlers:** Add `serverExternalPackages: ["rustchunk"]` to `next.config.ts` so the native `.node` addon is resolved externally.

### Python (Zero-Copy Buffer Protocol)

```python
import numpy as np
import rustchunk

data = b"# Title\n\nFast zero-copy chunking with SIMD scanning.\n"
res = rustchunk.chunk_offsets(
    data, max_tokens=512, overlap=64, mode="markdown", tokenizer="heuristic"
)

# Zero-copy read-only views (PEP 3118)
starts = np.asarray(res.starts)          # dtype=uint32, writeable=False
ends = memoryview(res.ends)              # format="I", readonly=True
token_lens = memoryview(res.token_lens)  # format="H"
kinds = memoryview(res.kinds)            # format="B"

# Materialized APIs (heuristic or exact BPE: "cl100k" / "o200k")
chunks_str = rustchunk.chunk_text(data.decode("utf-8"), tokenizer="cl100k")
chunks_bytes = rustchunk.chunk_text_bytes(data, mode="markdown")

# Batch-parallel file chunking (GIL released across Rayon workers)
files = rustchunk.chunk_files(["README.md", "crates/rustchunk-core/src/lib.rs"])
```

### CLI

```bash
cargo install rustchunk-cli
rustchunk ./repo --mode auto --tokenizer heuristic --format jsonl --metadata
rustchunk ./docs --mode markdown --tokenizer cl100k --max-tokens 512 --overlap 64 --format stats
rustchunk ./docs --mode auto --tokenizer-file ./tokenizer.json --format jsonl --metadata
```

### MSRV (Minimum Supported Rust Version)

Verified empirically in CI:
- **Rust `1.81`:** `rustchunk-core` and `rustchunk-token` (default and `bpe` features)
- **Rust `1.90`:** `rustchunk-token --all-features` (`hf-tokenizer`), `rustchunk-ast`, `rustchunk-cli`, `bindings/python`, and `bindings/node`

### Rust

```rust
use rustchunk_core::{text::TextSplitter, ChunkConfig, ChunkIndex, chunk_bytes};
use rustchunk_token::FastSimdEstimator;

let cfg = ChunkConfig::default();
let splitter = TextSplitter::new(true, cfg);
let sizer = FastSimdEstimator::new();
let mut out = ChunkIndex::new();
chunk_bytes(b"# Hello\n\nWorld.\n", &splitter, &sizer, &cfg, &mut out)?;
```

## Build, Test & Benchmark

```bash
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo bench -p rustchunk-core --bench chunk_bench -- --quick
cargo bench -p rustchunk-token --bench token_bench -- --quick
cd bindings/python && maturin develop --release && pytest tests -v
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
