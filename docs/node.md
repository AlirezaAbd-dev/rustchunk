# Node.js / TypeScript Guide (`rustchunk`)

Zero-copy, structure-aware text, Markdown, HTML, JSON/OpenAPI, and 11-language AST code chunker for Node.js, Bun, and Deno powered by Rust (`napi-rs` v3).

## Installation

```bash
npm install rustchunk
# or
pnpm add rustchunk
```

Prebuilt native addons are published for 6 targets:
- `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`
- `x86_64-apple-darwin`, `aarch64-apple-darwin`
- `x86_64-pc-windows-msvc`

Dual CJS (`require("rustchunk")`) and ESM (`import { ... } from "rustchunk"`) entrypoints are included with auto-generated TypeScript definitions (`index.d.ts`).

## Exported Functions

| Function | Execution | Returns | Use Case |
| :--- | :--- | :--- | :--- |
| `chunkOffsetsSync(input, options?)` | Sync (borrows input) | `ChunkResult` | Fastest in-memory zero-copy TypedArray offsets |
| `chunkOffsets(input, options?)` | Async (libuv pool) | `Promise<ChunkResult>` | Non-blocking offset chunking (copies input safely on JS thread) |
| `chunkTextSync(input, options?)` | Sync | `string[]` | Materialized chunks (auto-prepends Markdown table headers) |
| `chunkFiles(paths, options?)` | Async (Rayon) | `Promise<FileChunkResult[]>` | Batch parallel disk I/O returning per-file `.subarray()` views over a packed CSR batch |
| `chunkFilesFlat(paths, options?)` | Async (Rayon) | `Promise<FlatFileChunksResult>` | Zero-wrapper packed CSR batch (6 TypedArrays total, or 9 with metadata) for maximum throughput |
| `chunkFilesText(paths, options?)` | Async (Rayon) | `Promise<FileTextChunkResult[]>` | Single-pass disk read returning both `string[]` and `.subarray()` TypedArray views |
| `chunkFilesTextFlat(paths, options?)` | Async (Rayon) | `Promise<FlatFileTextChunksResult>` | Zero-wrapper packed CSR batch with flat `chunks: string[]` |
| `diffChunks(oldHashes, newHashes)` | Sync | `ChunkDiffResult` | Multiset-exact incremental diff over `BigUint64Array \| bigint[]` |

> **Performance tip:** Pass `Buffer` or `Uint8Array` to `chunkOffsetsSync` / `chunkTextSync` for the **zero-copy fast path** (Rust borrows the bytes directly with no copy). Passing a JS `string` triggers a V8 UTF-16 → UTF-8 transcode and heap copy on every call. For large multi-file batches (thousands of files), prefer `chunkFilesFlat` to avoid per-file JS object allocation while keeping only a handful of N-API TypedArrays.

## `ChunkOptions`

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `maxTokens` | `number` | `512` | Maximum token budget per chunk (`>= 1`) |
| `overlap` | `number` | `0` | Token overlap between consecutive chunks (`< maxTokens`) |
| `minTokens` | `number` | `32` | Minimum tokens before merging a trailing chunk |
| `mode` | `string` | `"markdown"` (`"auto"` for file APIs) | `"auto"`, `"text"`, `"markdown"`, `"html"`/`"htm"`, `"json"`/`"openapi"`, `"code"`, or any of the 11 AST language names/aliases |
| `tokenizer` | `string` | `"heuristic"` | `"heuristic"`, `"cl100k"`, `"o200k"`, or `"hf"` |
| `tokenizerPath` | `string` | `undefined` | Path to a HuggingFace `tokenizer.json` file (cached; auto-strips truncation/padding) |
| `tokenizerJson` | `string \| Buffer` | `undefined` | Raw HuggingFace `tokenizer.json` payload (cached; mutually exclusive with `tokenizerPath`) |
| `includeMetadata` | `boolean` | `false` | Opt-in `lineStarts`, `lineEnds`, `hashes`, `symbols`, `parentSymbols`, `headingPaths`, `tableHeaders` |

## `ChunkResult` Fields

| Field | Type | Notes |
| :--- | :--- | :--- |
| `starts` | `Uint32Array` | Byte start offsets (zero-copy backing store) |
| `ends` | `Uint32Array` | Byte end offsets (exclusive) |
| `tokenLens` | `Uint16Array` | Token count per chunk |
| `kinds` | `Uint8Array` | `0=Plain`, `1=Heading`, `2=CodeBlock`, `3=AstSymbol`, `4=Table`, `5=HtmlBlock`, `6=JsonNode` |
| `lineStarts` / `lineEnds` | `Uint32Array \| undefined` | 1-based inclusive line numbers (when `includeMetadata: true`) |
| `hashes` | `BigUint64Array \| undefined` | 64-bit `xxh3` content hashes (when `includeMetadata: true`) |
| `symbols` / `parentSymbols` | `(string \| null \| undefined)[] \| undefined` | AST symbol/parent or JSON leaf/parent key |
| `headingPaths` | `string[][] \| undefined` | Markdown/HTML heading stack or JSONPath key chain |
| `tableHeaders` | `(string \| null \| undefined)[] \| undefined` | Repeated GFM table header for continuation `Table` chunks |

## Quickstart Example

```ts
import { chunkOffsetsSync, chunkFilesText, diffChunks } from "rustchunk";

const buf = Buffer.from("# Title\n\nFast zero-copy chunking with SIMD scanning.\n");
const res = chunkOffsetsSync(buf, {
  maxTokens: 512,
  overlap: 64,
  mode: "markdown",
  tokenizer: "heuristic",
  includeMetadata: true,
});

// Zero-copy byte slicing
const firstChunk = buf.subarray(res.starts[0], res.ends[0]).toString("utf8");
console.log(firstChunk, res.lineStarts, res.headingPaths, res.hashes);

// Multiset-exact incremental diffing
const diff = diffChunks(res.hashes!, res.hashes!);
console.log(diff.added.length, diff.removed.length, diff.unchangedNew.length);

// Single-pass async file chunking with HuggingFace tokenizer.json
const files = await chunkFilesText(["./docs/guide.md"], {
  mode: "auto",
  tokenizerPath: "./tokenizer.json",
  includeMetadata: true,
});
```

## Next.js / Bundlers

Because `rustchunk` ships a native `.node` addon, declare it as an external package in `next.config.ts` / `next.config.mjs`:

```ts
export default {
  serverExternalPackages: ["rustchunk"],
};
```

## Benchmarks

Reproduce the isolated subprocess Node.js benchmark suite:

```bash
pnpm --dir bindings/node run build
node benches/e2e/bench_node.mjs
```
