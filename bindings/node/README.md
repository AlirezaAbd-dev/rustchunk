# rustchunk (Node.js / TypeScript)

Zero-copy, structure-aware text, Markdown, HTML, JSON/OpenAPI, and 11-language AST code chunker for Node.js, Bun, and Deno powered by Rust (`napi-rs` v3).

## Install

```bash
npm install rustchunk
# or
pnpm add rustchunk
```

## Quickstart

```ts
import { chunkOffsetsSync, chunkFilesText, diffChunks } from "rustchunk";

const buf = Buffer.from("# Title\n\nFast zero-copy chunking with SIMD scanning.\n");
const res = chunkOffsetsSync(buf, {
  maxTokens: 512,
  overlap: 64,
  mode: "markdown",
  tokenizer: "heuristic", // or "cl100k" | "o200k" | "hf"
  includeMetadata: true,
});

// Zero-copy TypedArray views
console.log(res.starts, res.ends, res.tokenLens, res.kinds);
console.log(res.lineStarts, res.lineEnds, res.hashes, res.headingPaths, res.tableHeaders);

// Multiset-exact incremental diffing
const diff = diffChunks(res.hashes!, res.hashes!);
console.log(diff.added.length, diff.removed.length, diff.unchangedNew.length);

// Single-pass async file chunking with HuggingFace tokenizer.json
const files = await chunkFilesText(["./README.md"], {
  mode: "auto",
  tokenizerPath: "./tokenizer.json",
  includeMetadata: true,
});
```

## Performance Tips

- Pass `Buffer` or `Uint8Array` to `chunkOffsetsSync` / `chunkTextSync` for the **zero-copy fast path** (Rust borrows the slice directly). Passing a JS `string` forces a V8 UTF-16 → UTF-8 transcode and copy on every call.
- For large multi-file batches, `chunkFilesFlat(paths, options)` returns a packed CSR batch (`fileOffsets` + contiguous TypedArrays) with zero per-file JS object allocation. `chunkFiles(paths, options)` wraps the same packed transfer with lightweight `.subarray()` views.

## Next.js / Bundlers

Because `rustchunk` ships a native `.node` addon, add it to `serverExternalPackages` in `next.config.ts` / `next.config.mjs`:

```ts
export default {
  serverExternalPackages: ["rustchunk"],
};
```

## Documentation

See the full repository documentation at [github.com/AlirezaAbd-dev/rustchunk](https://github.com/AlirezaAbd-dev/rustchunk).
