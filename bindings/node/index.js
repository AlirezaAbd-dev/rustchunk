"use strict";

const native = require("./native.js");

const {
  __napiBindingTarget,
  chunkOffsetsSync,
  chunkTextSync,
  chunkOffsets,
  chunkFilesFlat,
  chunkFilesTextFlat,
  diffChunks,
} = native;

/**
 * Asynchronous batch-parallel file chunking returning per-file `FileChunkResult`
 * objects backed by lightweight `.subarray()` views over a single packed CSR transfer.
 */
async function chunkFiles(paths, options) {
  const flat = await chunkFilesFlat(paths, options);
  const n = flat.paths.length;
  const offsets = flat.fileOffsets;
  const hasMeta = flat.lineStarts !== undefined;
  const out = new Array(n);

  for (let i = 0; i < n; i++) {
    const lo = offsets[i];
    const hi = offsets[i + 1];
    const chunks = {
      starts: flat.starts.subarray(lo, hi),
      ends: flat.ends.subarray(lo, hi),
      tokenLens: flat.tokenLens.subarray(lo, hi),
      kinds: flat.kinds.subarray(lo, hi),
    };
    if (hasMeta) {
      chunks.lineStarts = flat.lineStarts.subarray(lo, hi);
      chunks.lineEnds = flat.lineEnds.subarray(lo, hi);
      chunks.hashes = flat.hashes.subarray(lo, hi);
      chunks.symbols = flat.symbols.slice(lo, hi);
      chunks.parentSymbols = flat.parentSymbols.slice(lo, hi);
      chunks.headingPaths = flat.headingPaths.slice(lo, hi);
      chunks.tableHeaders = flat.tableHeaders.slice(lo, hi);
    }
    out[i] = {
      path: flat.paths[i],
      bytes: flat.bytes[i],
      chunks,
    };
  }
  return out;
}

/**
 * Single-pass asynchronous batch-parallel file chunking returning per-file
 * `FileTextChunkResult` objects backed by `.subarray()` views over a packed CSR transfer.
 */
async function chunkFilesText(paths, options) {
  const flat = await chunkFilesTextFlat(paths, options);
  const n = flat.paths.length;
  const offsets = flat.fileOffsets;
  const hasMeta = flat.lineStarts !== undefined;
  const out = new Array(n);

  for (let i = 0; i < n; i++) {
    const lo = offsets[i];
    const hi = offsets[i + 1];
    const entry = {
      path: flat.paths[i],
      chunks: flat.chunks.slice(lo, hi),
      starts: flat.starts.subarray(lo, hi),
      ends: flat.ends.subarray(lo, hi),
      tokenLens: flat.tokenLens.subarray(lo, hi),
      kinds: flat.kinds.subarray(lo, hi),
      length: hi - lo,
    };
    if (hasMeta) {
      entry.lineStarts = flat.lineStarts.subarray(lo, hi);
      entry.lineEnds = flat.lineEnds.subarray(lo, hi);
      entry.hashes = flat.hashes.subarray(lo, hi);
      entry.symbols = flat.symbols.slice(lo, hi);
      entry.parentSymbols = flat.parentSymbols.slice(lo, hi);
      entry.headingPaths = flat.headingPaths.slice(lo, hi);
      entry.tableHeaders = flat.tableHeaders.slice(lo, hi);
    }
    out[i] = entry;
  }
  return out;
}

module.exports = {
  __napiBindingTarget,
  chunkOffsetsSync,
  chunkTextSync,
  chunkOffsets,
  chunkFiles,
  chunkFilesFlat,
  chunkFilesText,
  chunkFilesTextFlat,
  diffChunks,
};
