# rustchunk

Structure-aware, token-budgeted text, Markdown, and AST code chunker written in Rust with zero-copy Python Buffer Protocol bindings (`abi3-py311`), runtime-dispatched AVX2/NEON/SWAR token estimation, and optional cached `cl100k_base` / `o200k_base` BPE sizing.

## Install

```bash
pip install rustchunk
pip install numpy  # optional, for zero-copy np.asarray views
```

Prebuilt wheels are available for **Linux** (`manylinux_2_28` x86_64/aarch64, `musllinux_1_2` x86_64), **macOS** (x86_64/aarch64), and **Windows** (x64) on Python **3.11+**.

## Highlights

- **1,747 MiB/s** zero-copy multilingual Markdown chunking (20 MiB, 50.0 MiB Peak RSS — 2.7× faster than `chonkie`, 11.2× faster than `langchain`).
- **2,029 MiB/s** batch-parallel file ingestion across 5,000 small files (25.3 MiB Peak RSS — 37.2× faster than `langchain`).
- **AST-aware code chunking** via `tree-sitter` for 11 languages: Python, TypeScript, TSX, Rust, Go, JavaScript/JSX, Java, C, C++, C#, and Ruby (all other languages and UTF-8 scripts work cleanly via SIMD `TextSplitter`).
- **Multilingual sentence-boundary splitting** for oversized prose paragraphs (Latin `.`/`!`/`?`, Persian/Arabic `؟`/`۔`, CJK `。`/`！`/`？`) with strict UTF-8 and decimal/URL preservation.
- **Exact BPE sizing** via cached `cl100k_base` and `o200k_base` tokenizers with $O(\log T)$ prefix-offset queries.

## Quickstart

```python
import numpy as np
import rustchunk

data = b"# Title\n\nFast zero-copy chunking with SIMD scanning.\n"
res = rustchunk.chunk_offsets(
    data, max_tokens=512, overlap=64, mode="markdown", tokenizer="heuristic"
)

# Zero-copy read-only PEP 3118 views (no copy, survive `del res`)
starts = np.asarray(res.starts)          # dtype=uint32, writeable=False
ends = memoryview(res.ends)              # format="I", readonly=True
token_lens = memoryview(res.token_lens)  # format="H"
kinds = memoryview(res.kinds)            # format="B" (0=Plain, 1=Heading, 2=CodeBlock, 3=AstSymbol)

# Materialized APIs (heuristic or exact BPE: "cl100k" / "o200k")
chunks_str = rustchunk.chunk_text(data.decode("utf-8"), tokenizer="cl100k")
chunks_bytes = rustchunk.chunk_text_bytes(data, mode="markdown")

# Batch-parallel file chunking (GIL released across Rayon workers)
files = rustchunk.chunk_files(["README.md", "app.py"], max_tokens=512, overlap=64)
for f in files:
    print(f.path, f.bytes, len(f.chunks))
```

## Full Documentation

- [Python API Reference & RAG Recipe](https://github.com/AlirezaAbd-dev/rustchunk/blob/main/docs/python.md)
- [CLI Guide](https://github.com/AlirezaAbd-dev/rustchunk/blob/main/docs/cli.md)
- [Rust Crates Guide](https://github.com/AlirezaAbd-dev/rustchunk/blob/main/docs/rust.md)
- [Architecture & Benchmarks](https://github.com/AlirezaAbd-dev/rustchunk/blob/main/docs/architecture.md)

## License

Dual-licensed under MIT OR Apache-2.0.
