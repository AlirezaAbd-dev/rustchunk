# rustchunk

[![CI](https://github.com/AlirezaAbd-dev/rustchunk/actions/workflows/ci.yml/badge.svg)](https://github.com/AlirezaAbd-dev/rustchunk/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rustchunk.svg)](https://pypi.org/project/rustchunk/)
[![crates.io](https://img.shields.io/crates/v/rustchunk-core.svg)](https://crates.io/crates/rustchunk-core)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Structure-aware, token-budgeted text, Markdown, and AST code chunker written in Rust.
Zero-copy Python Buffer Protocol bindings (`abi3-py311`), runtime-dispatched AVX2/NEON/SWAR token estimation, and optional cached `cl100k_base` / `o200k_base` BPE sizing.

## What is `rustchunk`?

When building **RAG (Retrieval-Augmented Generation)** pipelines, search indexes, or AI coding tools, large documents and repositories must be split into token-sized chunks before embedding or sending to an LLM. Naive character splitting breaks mid-sentence, corrupts multibyte UTF-8 scripts (like Persian, Arabic, CJK, or emoji), cuts inside fenced code blocks or functions, and bottlenecks on Python regex overhead.

`rustchunk` solves this in Rust while feeling native in Python:
- **Structure-aware:** Keeps Markdown headings, fenced code blocks (```` ``` ```` / `~~~`), and source-code AST nodes (`Python`, `TypeScript`, `TSX`, `Rust`, `Go`) intact. Other languages and all UTF-8 human languages work cleanly via the SIMD `TextSplitter`.
- **Zero-copy & cache-dense:** Returns byte-offset SoA arrays (`starts`, `ends`, `token_lens`, `kinds`) exposed directly to `memoryview` / `numpy.asarray` with zero string copies.
- **Accurate token budgets:** Ships a ~7 GiB/s branchless AVX2/NEON/SWAR heuristic estimator and optional single-pass exact `tiktoken` (`cl100k_base` / `o200k_base`) sizing.

## Documentation

| Guide | Contents |
| :--- | :--- |
| [**Python Guide**](docs/python.md) | `pip install rustchunk`, API comparison, full parameter & class reference, `ChunkKind` codes, RAG recipe, error handling |
| [**CLI Guide**](docs/cli.md) | `cargo install rustchunk-cli`, prebuilt binaries, flags, `stats` / `offsets` / `jsonl` schemas, `jq` pipelines |
| [**Rust Crates Guide**](docs/rust.md) | Crate layout, feature flags, `chunk_bytes`, `chunk_files_parallel`, `ExactBpeSizer`, custom `TokenSizer` |
| [**Architecture**](docs/architecture.md) | SoA `ChunkIndex`, hybrid I/O, `memmem` sharding, SIMD/SWAR math, `PreparedSizer`, PEP 3118 lifetime model |

## Benchmarks

**Environment:** Linux 7.0.0 x86_64 (12 logical cores), Python 3.14.4, `rustchunk 0.1.0`, `chonkie 2.0.0`, `langchain-text-splitters 1.2.0`, `tiktoken 0.14.0`, `numpy 2.6.0`. Each engine runs in a freshly spawned subprocess (1 warmup + 5 timed iterations); Peak RSS is measured via `/usr/bin/time -f %M`.

### Corpus A — Multilingual Markdown (~20 MiB, English + Persian UTF-8, in-memory)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rustchunk:offsets:heuristic:md` | **11.45** | **1747.03** | **568.1x** | 16410 | **50.0** |
| `rustchunk:bytes:heuristic:md` | 24.75 | 808.12 | 262.8x | 16410 | 70.0 |
| `rustchunk:text:heuristic:md` | 30.30 | 660.15 | 214.7x | 16410 | 139.8 |
| `chonkie:recursive:char:md` | 30.53 | 655.15 | 213.1x | 8951 | 99.2 |
| `langchain:md:char:md` | 128.67 | 155.44 | 50.5x | 9846 | 164.4 |
| `rustchunk:offsets:cl100k:md` | 833.46 | 24.00 | 7.8x | 13426 | 122.5 |
| `rustchunk:text:cl100k:md` | 837.44 | 23.88 | 7.8x | 13426 | 212.6 |
| `langchain:md:cl100k:md` | 6503.94 | 3.08 | 1.0x | 13426 | 235.3 |

### Corpus B — Multi-Language Code (40 × ~250 KiB ≈ 10 MiB, in-memory)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rustchunk:text_mode:heuristic:code` *(non-AST)* | **8.29** | **1192.32** | **133.7x** | 9980 | **31.8** |
| `langchain:lang:char:code` *(regex, non-AST)* | 80.33 | 123.02 | 13.8x | 5800 | 62.8 |
| `chonkie:code:char:code` *(non-tree-sitter)* | 120.94 | 81.71 | 9.2x | 5240 | 32.5 |
| `rustchunk:ast:heuristic:code` *(real tree-sitter AST)* | 410.52 | 24.07 | 2.7x | 9980 | 191.1 |
| `rustchunk:ast:cl100k:code` *(real tree-sitter + cl100k)* | 1107.87 | 8.92 | 1.0x | 8300 | 228.1 |

### Corpus C — Many Small Files (5,000 × ~4 KiB ≈ 20 MiB, disk I/O)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rustchunk:files:heuristic:small` | **9.59** | **2029.19** | **56.1x** | 15000 | **25.3** |
| `langchain:files:char:small` | 356.99 | 54.50 | 1.5x | 10000 | 52.4 |
| `rustchunk:files:cl100k:small` | 537.62 | 36.19 | 1.0x | 15000 | 56.5 |

> **Notes:**
> 1. On Corpus A, `rustchunk` emits more chunks than char-based splitters because its SIMD/SWAR estimator accounts for multibyte UTF-8 (e.g., Persian) token density, closely matching `cl100k_base` BPE counts.
> 2. On Corpus B, `chonkie 2.0.0`'s `CodeChunker` does not invoke `tree-sitter` (non-AST), so both apples-to-apples non-AST (`1,192.32 MiB/s`) and true `tree-sitter` AST (`24.07 MiB/s`, `410.52 ms` with per-language reusable `Parser` slots) numbers are reported transparently.

Reproduce all tables:

```bash
pip install -r benches/e2e/requirements.txt
python benches/e2e/bench_compare.py
```

## Quickstart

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
rustchunk ./repo --mode auto --tokenizer heuristic --format jsonl
rustchunk ./docs --mode markdown --tokenizer cl100k --max-tokens 512 --overlap 64 --format stats
```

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
