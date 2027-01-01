# fastchunk

Structure-aware, token-budgeted text, Markdown, and AST code chunker written in Rust.
Zero-copy Python Buffer Protocol bindings (`abi3-py311`), runtime-dispatched AVX2/NEON/SWAR token estimation, and optional cached `cl100k_base` / `o200k_base` BPE sizing.

## Benchmarks

**Environment:** Linux 7.0.0 x86_64 (12 logical cores), Python 3.14.4, `fastchunk 0.1.0`, `chonkie 2.0.0`, `langchain-text-splitters 1.2.0`, `tiktoken 0.14.0`, `numpy 2.6.0`. Each engine runs in a freshly spawned subprocess (1 warmup + 5 timed iterations); Peak RSS is measured via `/usr/bin/time -f %M`.

### Corpus A — Multilingual Markdown (~20 MiB, English + Persian UTF-8, in-memory)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fastchunk:offsets:heuristic:md` | **11.45** | **1747.03** | **568.1x** | 16410 | **50.0** |
| `fastchunk:bytes:heuristic:md` | 24.75 | 808.12 | 262.8x | 16410 | 70.0 |
| `fastchunk:text:heuristic:md` | 30.30 | 660.15 | 214.7x | 16410 | 139.8 |
| `chonkie:recursive:char:md` | 30.53 | 655.15 | 213.1x | 8951 | 99.2 |
| `langchain:md:char:md` | 128.67 | 155.44 | 50.5x | 9846 | 164.4 |
| `fastchunk:offsets:cl100k:md` | 833.46 | 24.00 | 7.8x | 13426 | 122.5 |
| `fastchunk:text:cl100k:md` | 837.44 | 23.88 | 7.8x | 13426 | 212.6 |
| `langchain:md:cl100k:md` | 6503.94 | 3.08 | 1.0x | 13426 | 235.3 |

### Corpus B — Multi-Language Code (40 × ~250 KiB ≈ 10 MiB, in-memory)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fastchunk:text_mode:heuristic:code` *(non-AST)* | **8.29** | **1192.32** | **133.7x** | 9980 | **31.8** |
| `langchain:lang:char:code` *(regex, non-AST)* | 80.33 | 123.02 | 13.8x | 5800 | 62.8 |
| `chonkie:code:char:code` *(non-tree-sitter)* | 120.94 | 81.71 | 9.2x | 5240 | 32.5 |
| `fastchunk:ast:heuristic:code` *(real tree-sitter AST)* | 410.52 | 24.07 | 2.7x | 9980 | 191.1 |
| `fastchunk:ast:cl100k:code` *(real tree-sitter + cl100k)* | 1107.87 | 8.92 | 1.0x | 8300 | 228.1 |

### Corpus C — Many Small Files (5,000 × ~4 KiB ≈ 20 MiB, disk I/O)

| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fastchunk:files:heuristic:small` | **9.59** | **2029.19** | **56.1x** | 15000 | **25.3** |
| `langchain:files:char:small` | 356.99 | 54.50 | 1.5x | 10000 | 52.4 |
| `fastchunk:files:cl100k:small` | 537.62 | 36.19 | 1.0x | 15000 | 56.5 |

> **Notes:**
> 1. On Corpus A, `fastchunk` emits more chunks than char-based splitters because its SIMD/SWAR estimator accounts for multibyte UTF-8 (e.g., Persian) token density, closely matching `cl100k_base` BPE counts.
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
import fastchunk

data = b"# Title\n\nFast zero-copy chunking with SIMD scanning.\n"
res = fastchunk.chunk_offsets(
    data, max_tokens=512, overlap=64, mode="markdown", tokenizer="heuristic"
)

# Zero-copy read-only views (PEP 3118)
starts = np.asarray(res.starts)          # dtype=uint32, writeable=False
ends = memoryview(res.ends)              # format="I", readonly=True
token_lens = memoryview(res.token_lens)  # format="H"
kinds = memoryview(res.kinds)            # format="B"

# Materialized APIs (heuristic or exact BPE: "cl100k" / "o200k")
chunks_str = fastchunk.chunk_text(data.decode("utf-8"), tokenizer="cl100k")
chunks_bytes = fastchunk.chunk_text_bytes(data, mode="markdown")

# Batch-parallel file chunking (GIL released across Rayon workers)
files = fastchunk.chunk_files(["README.md", "crates/fastchunk-core/src/lib.rs"])
```

### CLI

```bash
fastchunk ./repo --mode auto --tokenizer heuristic --format jsonl
fastchunk ./docs --mode markdown --tokenizer cl100k --max-tokens 512 --overlap 64 --format stats
```

### Rust

```rust
use fastchunk_core::{text::TextSplitter, ChunkConfig, ChunkIndex, chunk_bytes};
use fastchunk_token::FastSimdEstimator;

let cfg = ChunkConfig::default();
let splitter = TextSplitter::new(true, cfg);
let sizer = FastSimdEstimator::new();
let mut out = ChunkIndex::new();
chunk_bytes(b"# Hello\n\nWorld.\n", &splitter, &sizer, &cfg, &mut out)?;
```

## Architecture

- **SoA Layout (`ChunkIndex`)**: Stores `starts: Vec<u32>`, `ends: Vec<u32>`, `token_lens: Vec<u16>`, `kinds: Vec<u8>` so span merging scans 32 `u16` token lengths per 64-byte cache line with reusable per-worker buffers.
- **Hybrid I/O (`fastchunk-core/src/io.rs`)**: Reads files `<= 64 KiB` into a per-thread reusable buffer; uses `mmap` + `madvise` (`MADV_SEQUENTIAL`, `MADV_WILLNEED`) for larger files; skips `mmap` for empty files.
- **Fence-Aware SIMD Sharding (`fastchunk-core/src/parallel.rs`)**: Uses `memchr::memmem` to locate Markdown fence ranges, splits large buffers only at safe span boundaries, and executes `merge_spans` once sequentially for exact parallel == sequential equivalence.
- **Single-Pass BPE Sizing (`PreparedSizer`)**: `FastSimdEstimator` uses runtime-dispatched AVX2/NEON/SWAR with zero allocation; `ExactBpeSizer` caches `CoreBPE` behind `OnceLock` and builds a prefix-offset index for $O(\log T)$ range queries.
- **Zero-Copy Python Views (`bindings/python`)**: Exposes read-only PEP 3118 `BufferView` objects tied to `Arc<ChunkIndex>` under `abi3-py311`, plus direct `PyList_New` + `PyList_SetItem` materialization.

## Build, Test & Benchmark

```bash
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo bench -p fastchunk-core --bench chunk_bench -- --quick
cargo bench -p fastchunk-token --bench token_bench -- --quick
cd bindings/python && maturin develop --release && pytest tests -v
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
