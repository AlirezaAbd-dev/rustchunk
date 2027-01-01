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
- **Structure-aware:** Keeps Markdown headings, fenced code blocks (```` ``` ```` / `~~~`), multilingual prose sentences (Latin `.`/`!`/`?`, Persian/Arabic `؟`/`۔`, CJK `。`/`！`/`？`), and source-code AST nodes (`Python`, `TypeScript`, `TSX`, `Rust`, `Go`, `JavaScript`/JSX, `Java`, `C`, `C++`, `C#`, `Ruby`) intact. Other languages and all UTF-8 human languages work cleanly via the SIMD `TextSplitter`.
- **Zero-copy & cache-dense:** Returns byte-offset SoA arrays (`starts`, `ends`, `token_lens`, `kinds`) exposed directly to `memoryview` / `numpy.asarray` with zero string copies.
- **Accurate token budgets:** Ships a ~7 GiB/s branchless AVX2/NEON/SWAR heuristic estimator and optional single-pass exact `tiktoken` (`cl100k_base` / `o200k_base`) sizing.

## Documentation

| Guide | Contents |
| :--- | :--- |
| [**Python Guide**](docs/python.md) | `pip install rustchunk`, API comparison, full parameter & class reference, `ChunkKind` codes, RAG recipe, error handling |
| [**CLI Guide**](docs/cli.md) | `cargo install rustchunk-cli`, prebuilt binaries, flags, `stats` / `offsets` / `jsonl` schemas, `jq` pipelines |
| [**Rust Crates Guide**](docs/rust.md) | Crate layout, feature flags, `chunk_bytes`, `chunk_files_parallel`, `ExactBpeSizer`, custom `TokenSizer` |
| [**Architecture**](docs/architecture.md) | SoA `ChunkIndex`, hybrid I/O, `memmem` sharding, SIMD/SWAR math, sentence-boundary splitting, `PreparedSizer`, PEP 3118 lifetime model |
| [**Changelog**](CHANGELOG.md) | Release notes for `0.2.0`, `0.1.1`, and `0.1.0` |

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
