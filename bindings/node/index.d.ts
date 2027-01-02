export type {
  TypedArray,
  ChunkDiffResult,
  ChunkOptions,
  ChunkResult,
  FlatFileChunksResult,
  FlatFileTextChunksResult,
} from "./native.js";

export {
  __napiBindingTarget,
  chunkOffsetsSync,
  chunkTextSync,
  chunkOffsets,
  chunkFilesFlat,
  chunkFilesTextFlat,
  diffChunks,
} from "./native.js";

import type { ChunkOptions, ChunkResult } from "./native.js";

/** Per-file chunking result returned by `chunkFiles`. */
export interface FileChunkResult {
  path: string;
  bytes: number;
  chunks: ChunkResult;
}

/**
 * Single-pass per-file chunking result returned by `chunkFilesText`.
 *
 * Includes both zero-copy TypedArray offsets/metadata and UTF-8 chunk strings
 * sliced from the same file buffer to avoid double disk I/O.
 */
export interface FileTextChunkResult {
  path: string;
  chunks: Array<string>;
  starts: Uint32Array;
  ends: Uint32Array;
  tokenLens: Uint16Array;
  kinds: Uint8Array;
  length: number;
  lineStarts?: Uint32Array;
  lineEnds?: Uint32Array;
  hashes?: BigUint64Array;
  symbols?: Array<string | undefined | null>;
  parentSymbols?: Array<string | undefined | null>;
  headingPaths?: Array<Array<string>>;
  tableHeaders?: Array<string | undefined | null>;
}

/**
 * Asynchronous batch-parallel file chunking using rustchunk's hybrid I/O + Rayon pipeline.
 *
 * Internally transfers a single packed CSR batch across N-API and slices lightweight
 * `.subarray()` views over the shared backing TypedArrays for each file.
 */
export declare function chunkFiles(
  paths: Array<string>,
  options?: ChunkOptions | undefined | null,
): Promise<Array<FileChunkResult>>;

/**
 * Single-pass asynchronous batch-parallel file chunking returning both UTF-8 chunk strings
 * and zero-copy TypedArray offsets/metadata from a single disk read/mmap per file.
 */
export declare function chunkFilesText(
  paths: Array<string>,
  options?: ChunkOptions | undefined | null,
): Promise<Array<FileTextChunkResult>>;
