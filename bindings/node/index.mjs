import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const pkg = require("./index.js");

export const {
  chunkOffsetsSync,
  chunkTextSync,
  chunkOffsets,
  chunkFiles,
  chunkFilesFlat,
  chunkFilesText,
  chunkFilesTextFlat,
  diffChunks,
} = pkg;
export default pkg;
