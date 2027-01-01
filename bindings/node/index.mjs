import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const native = require("./index.js");

export const { chunkOffsetsSync, chunkTextSync, chunkOffsets, chunkFiles, chunkFilesText } = native;
export default native;
