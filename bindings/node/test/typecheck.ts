import {
  chunkFiles,
  chunkFilesFlat,
  chunkFilesText,
  chunkFilesTextFlat,
  chunkOffsets,
  chunkOffsetsSync,
  chunkTextSync,
  diffChunks,
  type ChunkDiffResult,
  type ChunkOptions,
  type ChunkResult,
  type FileChunkResult,
  type FileTextChunkResult,
  type FlatFileChunksResult,
  type FlatFileTextChunksResult,
} from "../index.js";

const opts: ChunkOptions = {
  maxTokens: 128,
  overlap: 16,
  minTokens: 8,
  mode: "markdown",
  tokenizer: "heuristic",
};

export async function sampleConsumer(data: Buffer, paths: string[]): Promise<void> {
  const syncRes: ChunkResult = chunkOffsetsSync(data, opts);
  const starts: Uint32Array = syncRes.starts;
  const ends: Uint32Array = syncRes.ends;
  const lens: Uint16Array = syncRes.tokenLens;
  const kinds: Uint8Array = syncRes.kinds;
  console.log(starts.length, ends.length, lens.length, kinds.length);

  const texts: string[] = chunkTextSync(data.toString("utf8"), { mode: "text" });
  console.log(texts.length);

  const asyncRes: ChunkResult = await chunkOffsets(new Uint8Array(data), { tokenizer: "cl100k" });
  console.log(asyncRes.starts.byteLength);

  const files: Array<FileChunkResult> = await chunkFiles(paths, { mode: "auto" });
  for (const f of files) {
    console.log(f.path, f.bytes, f.chunks.starts.length);
  }

  const flat: FlatFileChunksResult = await chunkFilesFlat(paths, { mode: "auto", includeMetadata: true });
  const flatOffsets: Uint32Array = flat.fileOffsets;
  const flatBytes: Uint32Array = flat.bytes;
  console.log(flat.paths.length, flatOffsets.length, flatBytes.length, flat.starts.length);

  const flatText: FlatFileTextChunksResult = await chunkFilesTextFlat(paths, { mode: "auto" });
  console.log(flatText.chunks.length, flatText.fileOffsets.length);

  const textFiles: Array<FileTextChunkResult> = await chunkFilesText(paths, {
    mode: "auto",
    includeMetadata: true,
  });
  for (const f of textFiles) {
    const first: string = f.chunks[0];
    const s: Uint32Array = f.starts;
    const e: Uint32Array = f.ends;
    const tl: Uint16Array = f.tokenLens;
    const k: Uint8Array = f.kinds;
    const len: number = f.length;
    const ls: Uint32Array | undefined = f.lineStarts;
    const le: Uint32Array | undefined = f.lineEnds;
    const hashes: BigUint64Array | undefined = f.hashes;
    const syms: Array<string | null | undefined> | undefined = f.symbols;
    const psyms: Array<string | null | undefined> | undefined = f.parentSymbols;
    const hps: Array<Array<string>> | undefined = f.headingPaths;
    const ths: Array<string | null | undefined> | undefined = f.tableHeaders;
    console.log(
      f.path,
      first,
      s.length,
      e.length,
      tl.length,
      k.length,
      len,
      ls,
      le,
      hashes,
      syms,
      psyms,
      hps,
      ths,
    );
  }

  const diff1: ChunkDiffResult = diffChunks(new BigUint64Array([1n, 2n]), new BigUint64Array([2n, 3n]));
  const diff2: ChunkDiffResult = diffChunks([1n, 2n], [2n, 3n]);
  console.log(diff1.added.length, diff2.removed.length);

  const hfOpts1: ChunkOptions = { tokenizer: "hf", tokenizerPath: "./tokenizer.json" };
  const hfOpts2: ChunkOptions = { tokenizerJson: Buffer.from("{}") };
  console.log(hfOpts1.tokenizerPath, hfOpts2.tokenizerJson);
}
