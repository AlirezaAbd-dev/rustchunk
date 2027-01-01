# Python Guide (`rustchunk`)

Zero-copy, structure-aware text, Markdown, and AST code chunker for Python 3.11+ powered by Rust (`abi3-py311`).

## Installation

```bash
pip install rustchunk
```

Optional (for zero-copy NumPy array views):

```bash
pip install numpy
```

Prebuilt wheels are published for Linux (`manylinux_2_28` x86_64/aarch64, `musllinux_1_2` x86_64), macOS (x86_64/aarch64), and Windows (x64).

---

## Choosing the Right API

| Function | Input | Returns | Best For |
| :--- | :--- | :--- | :--- |
| `chunk_offsets` | `bytes` | `ChunkResult` (zero-copy views) | Maximum throughput (~1.7 GiB/s) & lowest RAM when you slice bytes lazily or pass offsets to NumPy/Arrow/Rust |
| `chunk_text_bytes` | `bytes` | `list[bytes]` | Fast materialized UTF-8 chunks without CPython `str` decoding overhead (~808 MiB/s) |
| `chunk_text` | `str` | `list[str]` | Drop-in compatibility with LangChain / LlamaIndex / embedding SDKs expecting Python `str` (~660 MiB/s) |
| `chunk_files` | `list[str]` | `list[FileChunkResult]` | Batch-parallel ingestion across directories with the GIL released (~2.0 GiB/s on 5,000 small files) |

---

## Parameters & Valid Values

All functions share the same core chunking parameters:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_tokens` | `int` | `512` | Maximum token budget per chunk (`>= 1`). |
| `overlap` | `int` | `0` | Token overlap carried from the end of the previous chunk (`0 <= overlap < max_tokens`). |
| `min_tokens` | `int` | `32` | If the final chunk is smaller than `min_tokens` and fits after excluding overlap, it is merged into the previous chunk. |
| `mode` | `str` | `"markdown"` | Splitting mode (not passed to `chunk_files`, which auto-detects from file extension). |
| `tokenizer` | `str` | `"heuristic"` | Token counting backend (`"heuristic"`, `"cl100k"`, `"o200k"`, `"hf"`). |
| `include_metadata` | `bool` | `False` | Opt-in structural metadata (`line_starts`, `line_ends`, `hashes`, `symbols`, `parent_symbols`, `heading_paths`, `table_headers`). |
| `tokenizer_path` | `str \| None` | `None` | Path to a HuggingFace `tokenizer.json` file (cached; auto-strips truncation/padding). |
| `tokenizer_json` | `str \| bytes \| None` | `None` | Raw HuggingFace `tokenizer.json` payload (cached; mutually exclusive with `tokenizer_path`). |

### Supported `mode` Values

| Mode | Engine | Behavior |
| :--- | :--- | :--- |
| `"markdown"` | `TextSplitter` (Markdown) | Tracks headings (`#`–`######`), fenced code blocks (```` ``` ```` / `~~~`), header-preserving GFM pipe tables (`Table`), and blank-line paragraphs. Safe for all UTF-8 languages including Persian, Arabic, CJK, and emoji. |
| `"html"` / `"htm"` | `HtmlSplitter` | Pure-Rust semantic HTML block splitter skipping `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, and comments; extracts `<h1>`–`<h6>` heading breadcrumbs. |
| `"json"` / `"openapi"` | `JsonSplitter` | Pure-Rust flat-arena JSON/OpenAPI structural splitter emitting JSONPath `heading_path`, `symbol`, and `parent_symbol`; falls back cleanly to `TextSplitter` on malformed/deep JSON. |
| `"text"` | `TextSplitter` (Plain) | Splits on blank-line paragraphs, then `\n`, multilingual sentence boundaries (Latin `.`/`!`/`?`, Persian/Arabic `؟`/`۔`, CJK `。`/`！`/`？`), `' '`, and UTF-8 character boundaries. |
| `"python"` / `"py"` | `AstSplitter` (`tree-sitter`) | Splits on Python AST node boundaries (functions, classes, statements). |
| `"ts"` / `"typescript"` | `AstSplitter` (`tree-sitter`) | Splits on TypeScript AST node boundaries. |
| `"tsx"` | `AstSplitter` (`tree-sitter`) | Splits on TSX/React AST node boundaries. |
| `"rust"` / `"rs"` | `AstSplitter` (`tree-sitter`) | Splits on Rust AST node boundaries. |
| `"go"` | `AstSplitter` (`tree-sitter`) | Splits on Go AST node boundaries. |
| `"js"` / `"javascript"` / `"jsx"` | `AstSplitter` (`tree-sitter`) | Splits on JavaScript/JSX AST node boundaries (`.js`/`.jsx`/`.mjs`/`.cjs`). |
| `"java"` | `AstSplitter` (`tree-sitter`) | Splits on Java AST node boundaries (`.java`). |
| `"c"` | `AstSplitter` (`tree-sitter`) | Splits on C AST node boundaries (`.c`/`.h`). |
| `"cpp"` / `"c++"` / `"cxx"` | `AstSplitter` (`tree-sitter`) | Splits on C++ AST node boundaries (`.cpp`/`.cc`/`.cxx`/`.hpp`/`.hh`/`.hxx`). |
| `"cs"` / `"csharp"` / `"c#"` | `AstSplitter` (`tree-sitter`) | Splits on C# AST node boundaries (`.cs`). |
| `"rb"` / `"ruby"` | `AstSplitter` (`tree-sitter`) | Splits on Ruby AST node boundaries (`.rb`). |

> Files larger than `2 MiB` passed to `AstSplitter` automatically fall back to `TextSplitter` so `tree-sitter` never stalls on giant generated files. In `chunk_files`, `.h` defaults to C AST parsing; other languages (SQL, YAML, HTML, etc.) use `TextSplitter` automatically.

### Supported `tokenizer` Values

| Value | Backend | Speed | Accuracy |
| :--- | :--- | :--- | :--- |
| `"heuristic"` | Runtime-dispatched AVX2 / NEON / 64-bit SWAR | ~7.0–7.25 GiB/s | Fast byte-level approximation tuned for English, code, and multibyte UTF-8 (Persian/Arabic/CJK) |
| `"cl100k"` | Cached `tiktoken` (`cl100k_base`) + `PreparedSizer` | ~24–36 MiB/s | Exact GPT-4 / `text-embedding-3-*` token counts |
| `"o200k"` | Cached `tiktoken` (`o200k_base`) + `PreparedSizer` | ~24–36 MiB/s | Exact GPT-4o / o-series token counts |
| `"hf"` | Cached HuggingFace `tokenizer.json` (`tokenizers 0.23`, pure-Rust `fancy-regex`) | Varies by model | Exact token counts for any BPE/WordPiece/Unigram model (requires `tokenizer_path` or `tokenizer_json`; strips baked-in truncation/padding) |

### `ChunkKind` Codes (`res.kinds`)

| Code | Name | Meaning |
| :---: | :--- | :--- |
| `0` | `Plain` | Regular paragraph / plain text |
| `1` | `Heading` | Markdown heading line (`#`–`######`) |
| `2` | `CodeBlock` | Fenced Markdown code block (```` ``` ```` / `~~~`) |
| `3` | `AstSymbol` | Source-code AST node emitted by `tree-sitter` |
| `4` | `Table` | GFM Markdown pipe table chunk (continuation chunks record `table_header`) |
| `5` | `HtmlBlock` | Semantic HTML block emitted by `HtmlSplitter` |
| `6` | `JsonNode` | JSON / OpenAPI structural node emitted by `JsonSplitter` |

---

## Class Reference

### `BufferView`
Read-only 1D contiguous PEP 3118 Buffer Protocol view over a single SoA column of `ChunkIndex`.
- Compatible with `memoryview(...)` and `numpy.asarray(...)` with **zero copies**.
- Holds an `Arc<ChunkIndex>` reference, so views remain valid even after `del res` and `gc.collect()`.
- Attempting to request a writable buffer raises `BufferError` (or `TypeError` on `memoryview` item assignment).
- Supports `len(view)`.

### `ChunkResult`
Returned by `chunk_offsets(...)` and exposed as `file_res.chunks` from `chunk_files(...)`.

| Member | Type | Description |
| :--- | :--- | :--- |
| `starts` | `BufferView` (`uint32`, format `"I"`) | Inclusive UTF-8 byte start offset for each chunk |
| `ends` | `BufferView` (`uint32`, format `"I"`) | Exclusive UTF-8 byte end offset for each chunk |
| `token_lens` | `BufferView` (`uint16`, format `"H"`) | Token count for each chunk |
| `kinds` | `BufferView` (`uint8`, format `"B"`) | `ChunkKind` code (`0..=6`) |
| `line_starts` / `line_ends` | `BufferView \| None` (`uint32`, format `"I"`) | 1-based inclusive line numbers (when `include_metadata=True`) |
| `hashes` | `BufferView \| None` (`uint64`, format `"Q"`) | 64-bit `xxh3` content hashes (when `include_metadata=True`) |
| `symbols` / `parent_symbols` | `list[str \| None] \| None` | AST symbol/parent or JSON leaf/parent key |
| `heading_paths` | `list[list[str]] \| None` | Markdown/HTML heading stack or JSONPath key chain |
| `table_headers` | `list[str \| None] \| None` | Repeated GFM table header for continuation `Table` chunks |
| `__len__()` | `int` | Number of chunks |
| `extract_texts(data: bytes)` | `list[str]` | Validates bounds + UTF-8 and materializes chunk strings |
| `extract_bytes(data: bytes)` | `list[bytes]` | Validates bounds and materializes chunk byte slices |

### `ChunkDiffResult` & `diff_chunks(old_hashes, new_hashes)`
Multiset-exact incremental diff over `Buffer` (`uint64`) or `Sequence[int]` chunk hashes. Exposes read-only zero-copy `uint32` `BufferView` properties: `added`, `removed`, `unchanged_old`, and `unchanged_new`.

> `chunk_text(..., mode="markdown")` automatically prepends `table_header` on continuation `Table` chunks so split Markdown tables arrive self-contained.

### `FileChunkResult`
Returned in a list by `chunk_files(...)`.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `path` | `str` | Path to the processed file |
| `bytes` | `int` | File size in bytes |
| `chunks` | `ChunkResult` | Zero-copy chunk offsets and metadata for this file |

---

## End-to-End RAG Ingestion Recipe

```python
from pathlib import Path
import numpy as np
import rustchunk

# 1. Batch-chunk an entire repo (docs + source code) in parallel with GIL released
paths = [
    str(p)
    for p in Path("my_repo").rglob("*")
    if p.suffix in {".md", ".py", ".ts", ".tsx", ".rs", ".go"}
]
results = rustchunk.chunk_files(
    paths,
    max_tokens=512,
    overlap=64,
    min_tokens=32,
    tokenizer="cl100k",  # exact BPE token counts
)

# 2. Consume zero-copy offsets or materialize text lazily
documents = []
for file_res in results:
    raw = Path(file_res.path).read_bytes()
    starts = np.asarray(file_res.chunks.starts)
    ends = np.asarray(file_res.chunks.ends)
    lens = np.asarray(file_res.chunks.token_lens)
    kinds = np.asarray(file_res.chunks.kinds)

    for s, e, tok, kind in zip(starts, ends, lens, kinds):
        documents.append({
            "path": file_res.path,
            "start": int(s),
            "end": int(e),
            "tokens": int(tok),
            "kind": int(kind),
            "text": raw[int(s):int(e)].decode("utf-8"),
        })

print(f"Prepared {len(documents)} chunks across {len(results)} files.")
```

---

## Error Handling

| Exception | When Raised |
| :--- | :--- |
| `ValueError` | Invalid `mode`, invalid `tokenizer`, `max_tokens == 0`, `overlap >= max_tokens`, input larger than `u32::MAX` bytes, or invalid UTF-8 / out-of-bounds slice in `extract_texts` / `extract_bytes`. |
| `OSError` | File I/O failure in `chunk_files` (e.g., missing file or permission denied). |
| `BufferError` | Attempting to request a writable buffer from a `BufferView`. |
