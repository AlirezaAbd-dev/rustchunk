import assert from "node:assert/strict";
import fsSync from "node:fs";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { createRequire } from "node:module";

import {
  chunkFiles,
  chunkFilesFlat,
  chunkFilesText,
  chunkFilesTextFlat,
  chunkOffsets,
  chunkOffsetsSync,
  chunkTextSync,
  diffChunks,
} from "../index.mjs";

const require = createRequire(import.meta.url);
const cjs = require("../index.js");

const MD_SAMPLE = [
  "# Heading One",
  "",
  "RustChunk uses SIMD newline scanning and zero-copy offsets.",
  "",
  "```rust",
  "fn main() {",
  '    println!("hello");',
  "}",
  "```",
  "",
  "این یک متن فارسی آزمایشی با ایموجی 🚀 و کاراکترهای چندبایتی است.",
  "",
  "## Second Section",
  "",
  "Another paragraph for chunk boundary testing.",
  "",
].join("\n");

const AST_SAMPLES = [
  ["python", "py", "def alpha(x: int) -> int:\n    return x + 1\n\ndef beta(y: int) -> int:\n    return y * 2\n"],
  ["ts", "ts", "export function greet(name: string): string { return name; }\n\nexport const X = 1;\n"],
  ["tsx", "tsx", "export const App = () => <div>Hello</div>;\n\nexport const Foo = () => <span />;\n"],
  ["rust", "rs", "pub fn add(a: i32, b: i32) -> i32 { a + b }\n\npub fn sub(a: i32, b: i32) -> i32 { a - b }\n"],
  ["go", "go", "package main\n\nfunc main() {}\n"],
  ["js", "js", "export function add(a, b) { return a + b; }\n\nexport const Card = () => <div />;\n"],
  ["java", "java", "public class Alpha {}\n\npublic class Beta {}\n"],
  ["c", "c", "int add(int a, int b) { return a + b; }\n\nint sub(int a, int b) { return a - b; }\n"],
  ["cpp", "cpp", "int add(int a, int b) { return a + b; }\n\nclass Box {};\n"],
  ["csharp", "cs", "public class Foo { public int X() => 1; }\n\npublic class Bar {}\n"],
  ["ruby", "rb", "def alpha\n  1\nend\n\ndef beta\n  2\nend\n"],
];

test("dual CJS and ESM entrypoints export identical API", () => {
  assert.equal(typeof cjs.chunkOffsetsSync, "function");
  assert.equal(typeof cjs.chunkTextSync, "function");
  assert.equal(typeof cjs.chunkOffsets, "function");
  assert.equal(typeof cjs.chunkFiles, "function");
  assert.equal(typeof cjs.chunkFilesFlat, "function");
  assert.equal(typeof cjs.chunkFilesText, "function");
  assert.equal(typeof cjs.chunkFilesTextFlat, "function");
  assert.equal(typeof cjs.diffChunks, "function");
  assert.equal(typeof chunkOffsetsSync, "function");
  assert.equal(typeof chunkTextSync, "function");
  assert.equal(typeof chunkOffsets, "function");
  assert.equal(typeof chunkFiles, "function");
  assert.equal(typeof chunkFilesFlat, "function");
  assert.equal(typeof chunkFilesText, "function");
  assert.equal(typeof chunkFilesTextFlat, "function");
  assert.equal(typeof diffChunks, "function");
});

test("zero-copy typed arrays and exact byte-offset slicing", async () => {
  const buf = Buffer.from(MD_SAMPLE, "utf8");
  const u8 = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const opts = { maxTokens: 24, overlap: 0, minTokens: 4, mode: "markdown" };

  const resBuf = chunkOffsetsSync(buf, opts);
  const resU8 = chunkOffsetsSync(u8, opts);
  const resStr = chunkOffsetsSync(MD_SAMPLE, opts);
  const resAsync = await chunkOffsets(buf, opts);
  const texts = chunkTextSync(buf, opts);

  assert.ok(resBuf.starts instanceof Uint32Array);
  assert.ok(resBuf.ends instanceof Uint32Array);
  assert.ok(resBuf.tokenLens instanceof Uint16Array);
  assert.ok(resBuf.kinds instanceof Uint8Array);
  assert.ok(resBuf.starts.length > 1);

  assert.deepEqual(resU8.starts, resBuf.starts);
  assert.deepEqual(resStr.starts, resBuf.starts);
  assert.deepEqual(resAsync.starts, resBuf.starts);
  assert.deepEqual(resAsync.ends, resBuf.ends);
  assert.deepEqual(resAsync.tokenLens, resBuf.tokenLens);
  assert.deepEqual(resAsync.kinds, resBuf.kinds);
  assert.equal(texts.length, resBuf.starts.length);

  for (let i = 0; i < resBuf.starts.length; i++) {
    const slice = buf.subarray(resBuf.starts[i], resBuf.ends[i]).toString("utf8");
    assert.equal(slice, texts[i]);
  }
});

test("English, Persian, and CJK multilingual sentence splitting", () => {
  const en =
    "First sentence ends cleanly. Second sentence has 3.14159 inside! Third sentence ends? Fourth sentence finishes.";
  const enChunks = chunkTextSync(en, {
    maxTokens: 16,
    overlap: 0,
    minTokens: 0,
    mode: "text",
  });
  assert.ok(enChunks.length >= 2);
  assert.match(enChunks[0], /[.!?] $/);

  const fa =
    "این اولین جمله فارسی است؟ جمله دوم ادامه دارد» جمله سوم برای تست است. پایان متن.";
  const faChunks = chunkTextSync(fa, {
    maxTokens: 20,
    overlap: 0,
    minTokens: 0,
    mode: "text",
  });
  assert.ok(faChunks.length >= 2);
  assert.match(faChunks[0], /[؟».] $/);

  const cjk = "これは最初の文です。次の文は続きます！質問もあります？最後の文です。";
  const cjkChunks = chunkTextSync(cjk, {
    maxTokens: 16,
    overlap: 0,
    minTokens: 0,
    mode: "text",
  });
  assert.ok(cjkChunks.length >= 2);
  assert.match(cjkChunks[0], /[。！？]$/);
});

test("all 11 AST languages emit AstSymbol (kind === 3)", () => {
  for (const [mode, , sample] of AST_SAMPLES) {
    const buf = Buffer.from(sample, "utf8");
    const res = chunkOffsetsSync(buf, {
      maxTokens: 16,
      overlap: 0,
      minTokens: 1,
      mode,
    });
    assert.ok(res.starts.length >= 1, `no chunks for ${mode}`);
    for (let i = 0; i < res.kinds.length; i++) {
      assert.equal(res.kinds[i], 3, `expected AstSymbol for ${mode}, got ${res.kinds[i]}`);
    }
  }
});

test("exact cl100k and o200k BPE tokenizers", () => {
  const sample = Buffer.from("Hello, world! Testing exact BPE parity.", "utf8");
  for (const tokenizer of ["cl100k", "o200k"]) {
    const res = chunkOffsetsSync(sample, {
      maxTokens: 512,
      overlap: 0,
      minTokens: 1,
      mode: "text",
      tokenizer,
    });
    assert.equal(res.starts.length, 1);
    assert.ok(res.tokenLens[0] > 0 && res.tokenLens[0] < 20);
  }
});

test("async chunkFiles over mixed code and Markdown temp directory", async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-node-"));
  try {
    const paths = [];
    const mdPath = path.join(tmpDir, "README.md");
    await fs.writeFile(mdPath, MD_SAMPLE, "utf8");
    paths.push(mdPath);

    for (const [, ext, sample] of AST_SAMPLES) {
      const p = path.join(tmpDir, `sample.${ext}`);
      await fs.writeFile(p, sample, "utf8");
      paths.push(p);
    }

    const results = await chunkFiles(paths, {
      maxTokens: 16,
      overlap: 0,
      minTokens: 1,
      mode: "auto",
      tokenizer: "heuristic",
    });

    assert.equal(results.length, paths.length);
    for (const r of results) {
      assert.ok(r.bytes > 0);
      assert.ok(r.chunks.starts instanceof Uint32Array);
      assert.ok(r.chunks.starts.length >= 1);
      if (!r.path.endsWith(".md")) {
        for (let i = 0; i < r.chunks.kinds.length; i++) {
          assert.equal(r.chunks.kinds[i], 3, `expected AstSymbol for ${r.path}`);
        }
      }
    }
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test("input validation and error handling", async () => {
  assert.throws(() => chunkOffsetsSync("hi", { mode: "unknown" }), /unsupported mode/);
  assert.throws(() => chunkOffsetsSync("hi", { tokenizer: "bad" }), /unsupported tokenizer/);
  assert.throws(() => chunkOffsetsSync("hi", { maxTokens: 0 }), /maxTokens/);
  assert.throws(() => chunkOffsetsSync("hi", { maxTokens: 16, overlap: 16 }), /overlap/);
  await assert.rejects(
    () => chunkFiles(["/nonexistent/path/that/does/not/exist.md"]),
    /No such file|not found|os error/i,
  );
  await assert.rejects(
    () => chunkFilesText(["/nonexistent/path/that/does/not/exist.md"]),
    /No such file|not found|os error/i,
  );
});

test("single-pass chunkFilesText matches byte-offset slices across Markdown and AST files", async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-node-text-"));
  try {
    const paths = [];
    const mdPath = path.join(tmpDir, "README.md");
    await fs.writeFile(mdPath, MD_SAMPLE, "utf8");
    paths.push(mdPath);

    for (const [, ext, sample] of AST_SAMPLES) {
      const p = path.join(tmpDir, `sample.${ext}`);
      await fs.writeFile(p, sample, "utf8");
      paths.push(p);
    }

    const results = await chunkFilesText(paths, {
      maxTokens: 16,
      overlap: 0,
      minTokens: 1,
      mode: "auto",
      tokenizer: "heuristic",
    });

    assert.equal(results.length, paths.length);
    for (const r of results) {
      assert.ok(r.starts instanceof Uint32Array);
      assert.ok(r.ends instanceof Uint32Array);
      assert.ok(r.tokenLens instanceof Uint16Array);
      assert.ok(r.kinds instanceof Uint8Array);
      assert.equal(r.chunks.length, r.length);
      assert.equal(r.starts.length, r.length);
      assert.equal(r.ends.length, r.length);
      assert.equal(r.tokenLens.length, r.length);
      assert.equal(r.kinds.length, r.length);
      assert.ok(r.length >= 1);

      const raw = fsSync.readFileSync(r.path);
      for (let i = 0; i < r.length; i++) {
        assert.equal(r.chunks[i], raw.subarray(r.starts[i], r.ends[i]).toString("utf8"));
      }
      if (!r.path.endsWith(".md")) {
        for (let i = 0; i < r.kinds.length; i++) {
          assert.equal(r.kinds[i], 3, `expected AstSymbol for ${r.path}`);
        }
      }
    }
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test("includeMetadata defaults to undefined across sync and async APIs", async () => {
  const buf = Buffer.from(MD_SAMPLE, "utf8");
  const syncRes = chunkOffsetsSync(buf, { mode: "markdown" });
  const syncFalse = chunkOffsetsSync(buf, { mode: "markdown", includeMetadata: false });
  const asyncRes = await chunkOffsets(buf, { mode: "markdown" });

  for (const r of [syncRes, syncFalse, asyncRes]) {
    assert.equal(r.lineStarts, undefined);
    assert.equal(r.lineEnds, undefined);
    assert.equal(r.symbols, undefined);
    assert.equal(r.parentSymbols, undefined);
    assert.equal(r.headingPaths, undefined);
  }

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-node-nometa-"));
  try {
    const mdPath = path.join(tmpDir, "doc.md");
    await fs.writeFile(mdPath, MD_SAMPLE, "utf8");
    const [f] = await chunkFiles([mdPath]);
    const [ft] = await chunkFilesText([mdPath]);
    for (const r of [f.chunks, ft]) {
      assert.equal(r.lineStarts, undefined);
      assert.equal(r.lineEnds, undefined);
      assert.equal(r.symbols, undefined);
      assert.equal(r.parentSymbols, undefined);
      assert.equal(r.headingPaths, undefined);
    }
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test("includeMetadata: LF/CRLF line numbers, fence isolation, heading stack resets", async () => {
  const md = [
    "# Top",
    "",
    "## Sub A",
    "",
    "```bash",
    "# NOT A HEADING",
    "echo hi",
    "```",
    "",
    "### Deep",
    "",
    "~~~python",
    "## ALSO NOT A HEADING",
    "~~~",
    "",
    "## Sub B",
    "",
    "Body under Sub B.",
    "",
  ].join("\n");

  const res = chunkOffsetsSync(Buffer.from(md, "utf8"), {
    maxTokens: 6,
    minTokens: 0,
    mode: "markdown",
    includeMetadata: true,
  });
  const asyncRes = await chunkOffsets(Buffer.from(md, "utf8"), {
    maxTokens: 6,
    minTokens: 0,
    mode: "markdown",
    includeMetadata: true,
  });

  assert.ok(res.lineStarts instanceof Uint32Array);
  assert.ok(res.lineEnds instanceof Uint32Array);
  assert.equal(res.lineStarts.length, res.starts.length);
  assert.equal(res.lineEnds.length, res.starts.length);
  assert.deepEqual(asyncRes.lineStarts, res.lineStarts);
  assert.deepEqual(asyncRes.lineEnds, res.lineEnds);
  assert.deepEqual(asyncRes.headingPaths, res.headingPaths);

  for (let i = 0; i < res.starts.length; i++) {
    assert.ok(res.lineStarts[i] >= 1 && res.lineStarts[i] <= res.lineEnds[i]);
  }
  const flatHeadings = res.headingPaths.flat();
  assert.ok(!flatHeadings.includes("NOT A HEADING"));
  assert.ok(!flatHeadings.includes("ALSO NOT A HEADING"));
  assert.ok(res.headingPaths.some((p) => p.length === 3 && p[0] === "Top" && p[1] === "Sub A" && p[2] === "Deep"));
  assert.ok(res.headingPaths.some((p) => p.length === 2 && p[0] === "Top" && p[1] === "Sub B"));

  // CRLF line counting accuracy.
  const crlf = Buffer.from("line1\r\nline2\r\n\r\nline4\r\n", "utf8");
  const crlfRes = chunkOffsetsSync(crlf, {
    maxTokens: 4,
    minTokens: 0,
    mode: "text",
    includeMetadata: true,
  });
  assert.equal(crlfRes.lineStarts[0], 1);
  assert.ok(crlfRes.lineEnds[crlfRes.lineEnds.length - 1] >= 4);
});

test("includeMetadata: AST symbols, parentSymbols, and oversized split propagation", async () => {
  const tsClass = [
    "export class Calc {",
    "  compute(x: number): number {",
    ...Array.from({ length: 24 }, (_, i) => `    const v${i} = x + ${i};`),
    "    return x;",
    "  }",
    "}",
    "",
  ].join("\n");

  const syncRes = chunkOffsetsSync(Buffer.from(tsClass, "utf8"), {
    maxTokens: 24,
    minTokens: 0,
    mode: "ts",
    includeMetadata: true,
  });
  assert.ok(syncRes.starts.length >= 2);
  const matching = syncRes.symbols.filter(
    (s, i) => s === "compute" && syncRes.parentSymbols[i] === "Calc",
  );
  assert.ok(matching.length >= 2, `expected oversized compute/Calc propagation, got ${JSON.stringify({ symbols: syncRes.symbols, parents: syncRes.parentSymbols })}`);

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-node-meta-"));
  try {
    const tsPath = path.join(tmpDir, "calc.ts");
    await fs.writeFile(tsPath, tsClass, "utf8");

    const [f] = await chunkFiles([tsPath], {
      maxTokens: 24,
      minTokens: 0,
      includeMetadata: true,
    });
    const [ft] = await chunkFilesText([tsPath], {
      maxTokens: 24,
      minTokens: 0,
      includeMetadata: true,
    });

    assert.deepEqual(f.chunks.lineStarts, syncRes.lineStarts);
    assert.deepEqual(f.chunks.lineEnds, syncRes.lineEnds);
    assert.deepEqual(f.chunks.symbols, syncRes.symbols);
    assert.deepEqual(f.chunks.parentSymbols, syncRes.parentSymbols);

    assert.deepEqual(ft.lineStarts, syncRes.lineStarts);
    assert.deepEqual(ft.lineEnds, syncRes.lineEnds);
    assert.deepEqual(ft.symbols, syncRes.symbols);
    assert.deepEqual(ft.parentSymbols, syncRes.parentSymbols);
    assert.equal(ft.chunks.length, ft.length);
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test("xxh3 hashes (BigUint64Array) and multiset diffChunks with line-shift stability", () => {
  const noMeta = chunkOffsetsSync("hello\n", { mode: "text" });
  assert.equal(noMeta.hashes, undefined);

  const oldSrc = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n";
  const newSrc =
    "# added header\ndef alpha():\n    return 1\n\ndef beta():\n    return 2\n\ndef gamma():\n    return 3\n";
  const oldRes = chunkOffsetsSync(Buffer.from(oldSrc, "utf8"), {
    maxTokens: 10,
    minTokens: 0,
    mode: "python",
    includeMetadata: true,
  });
  const newRes = chunkOffsetsSync(Buffer.from(newSrc, "utf8"), {
    maxTokens: 10,
    minTokens: 0,
    mode: "python",
    includeMetadata: true,
  });

  assert.ok(oldRes.hashes instanceof BigUint64Array);
  assert.ok(newRes.hashes instanceof BigUint64Array);
  assert.equal(oldRes.hashes.length, oldRes.starts.length);

  const d1 = diffChunks(oldRes.hashes, newRes.hashes);
  const d2 = diffChunks(Array.from(oldRes.hashes), Array.from(newRes.hashes));
  assert.ok(d1.added instanceof Uint32Array);
  assert.ok(d1.removed instanceof Uint32Array);
  assert.ok(d1.unchangedOld instanceof Uint32Array);
  assert.ok(d1.unchangedNew instanceof Uint32Array);
  assert.deepEqual(d1.unchangedOld, d2.unchangedOld);
  assert.deepEqual(d1.added, d2.added);
  assert.deepEqual(d1.removed, d2.removed);
  assert.equal(d1.unchangedOld.length, 2);
  assert.ok(d1.added.length >= 1);
  assert.equal(d1.removed.length, 0);
});

test("markdown table headers, html, and json/openapi modes", async () => {
  const tableMd = [
    "| Key | Value |",
    "| --- | ----- |",
    "| alpha | 1000 |",
    "| beta  | 2000 |",
    "| gamma | 3000 |",
    "| delta | 4000 |",
    "",
  ].join("\n");
  const tMeta = chunkOffsetsSync(tableMd, {
    maxTokens: 18,
    minTokens: 0,
    mode: "markdown",
    includeMetadata: true,
  });
  assert.ok(Array.isArray(tMeta.tableHeaders));
  assert.equal(tMeta.tableHeaders[0], null);
  assert.equal(tMeta.tableHeaders[1], "| Key | Value |\n| --- | ----- |\n");
  const tTexts = chunkTextSync(tableMd, { maxTokens: 18, minTokens: 0, mode: "markdown" });
  assert.ok(tTexts.length >= 2);
  assert.ok(tTexts[1].startsWith("| Key | Value |\n| --- | ----- |\n"));

  const html =
    "<html><head><script>secret()</script></head><body><h1>Docs</h1><p>Hello HTML.</p></body></html>";
  const hRes = chunkOffsetsSync(Buffer.from(html, "utf8"), {
    maxTokens: 8,
    minTokens: 0,
    mode: "html",
    includeMetadata: true,
  });
  assert.ok(Array.from(hRes.kinds).every((k) => k === 5));
  assert.ok(hRes.headingPaths.some((p) => p.includes("Docs")));

  const openapi =
    '{"openapi":"3.1.0","paths":{"/v1/items":{"get":{"summary":"List items with pagination and filtering support"},"post":{"summary":"Create an item in the store with full validation"}}}}';
  const jRes = chunkOffsetsSync(Buffer.from(openapi, "utf8"), {
    maxTokens: 32,
    minTokens: 0,
    mode: "openapi",
    includeMetadata: true,
  });
  assert.ok(Array.from(jRes.kinds).every((k) => k === 6));
  assert.ok(jRes.symbols.includes("post"));
  assert.ok(jRes.parentSymbols.includes("/v1/items"));

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-phase2-"));
  try {
    const mdPath = path.join(tmpDir, "table.md");
    const htmlPath = path.join(tmpDir, "page.html");
    const jsonPath = path.join(tmpDir, "api.json");
    await fs.writeFile(mdPath, tableMd, "utf8");
    await fs.writeFile(htmlPath, html, "utf8");
    await fs.writeFile(jsonPath, openapi, "utf8");
    const out = await chunkFilesText([mdPath, htmlPath, jsonPath], {
      maxTokens: 18,
      minTokens: 0,
      includeMetadata: true,
    });
    assert.ok(out[0].chunks.length >= 2);
    assert.ok(out[0].chunks[1].startsWith("| Key | Value |\n| --- | ----- |\n"));
    assert.equal(out[0].tableHeaders[1], "| Key | Value |\n| --- | ----- |\n");
    assert.ok(Array.from(out[1].kinds).every((k) => k === 5));
    assert.ok(Array.from(out[2].kinds).every((k) => k === 6));
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

const HF_WORDPIECE_JSON = JSON.stringify({
  version: "1.0",
  truncation: { max_length: 8, strategy: "LongestFirst", stride: 0, direction: "Right" },
  padding: {
    strategy: { Fixed: 16 },
    direction: "Right",
    pad_to_multiple_of: null,
    pad_id: 0,
    pad_type_id: 0,
    pad_token: "[PAD]",
  },
  added_tokens: [
    { id: 0, content: "[PAD]", single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
    { id: 1, content: "[UNK]", single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
  ],
  normalizer: { type: "Lowercase" },
  pre_tokenizer: { type: "Whitespace" },
  post_processor: null,
  decoder: null,
  model: {
    type: "WordPiece",
    unk_token: "[UNK]",
    continuing_subword_prefix: "##",
    max_input_chars_per_word: 100,
    vocab: { "[PAD]": 0, "[UNK]": 1, hello: 2, world: 3, rust: 4, chunk: 5, fast: 6 },
  },
});

test("hf tokenizerPath and tokenizerJson strip truncation/padding and validate args", async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-hf-node-"));
  try {
    const tokPath = path.join(tmpDir, "tokenizer.json");
    await fs.writeFile(tokPath, HF_WORDPIECE_JSON, "utf8");
    const doc = "hello world rust chunk fast ".repeat(25); // 125 tokens

    const rPath = chunkOffsetsSync(doc, { maxTokens: 20, minTokens: 0, mode: "text", tokenizerPath: tokPath });
    const rStr = chunkOffsetsSync(doc, { maxTokens: 20, minTokens: 0, mode: "text", tokenizerJson: HF_WORDPIECE_JSON });
    const rBuf = chunkOffsetsSync(doc, {
      maxTokens: 20,
      minTokens: 0,
      mode: "text",
      tokenizer: "hf",
      tokenizerJson: Buffer.from(HF_WORDPIECE_JSON, "utf8"),
    });
    assert.deepEqual(rPath.tokenLens, rStr.tokenLens);
    assert.deepEqual(rPath.tokenLens, rBuf.tokenLens);
    const total = Array.from(rPath.tokenLens).reduce((a, b) => a + b, 0);
    assert.equal(total, 125);
    assert.ok(rPath.starts.length >= 7);

    const rAsync = await chunkOffsets(doc, { maxTokens: 20, minTokens: 0, mode: "text", tokenizerPath: tokPath });
    assert.deepEqual(rAsync.tokenLens, rPath.tokenLens);

    const docPath = path.join(tmpDir, "doc.txt");
    await fs.writeFile(docPath, doc, "utf8");
    const [ft] = await chunkFilesText([docPath], { maxTokens: 20, minTokens: 0, tokenizerPath: tokPath });
    assert.equal(ft.chunks.length, rPath.starts.length);

    assert.throws(() => chunkOffsetsSync(doc, { tokenizer: "hf" }));
    assert.throws(() => chunkOffsetsSync(doc, { tokenizerPath: tokPath, tokenizerJson: HF_WORDPIECE_JSON }));
    assert.throws(() => chunkOffsetsSync(doc, { tokenizer: "cl100k", tokenizerJson: HF_WORDPIECE_JSON }));
    assert.throws(() => chunkOffsetsSync(doc, { tokenizerJson: "{bad json" }));
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test("chunkFilesFlat CSR layout and chunkFiles shared-backing subarray parity", async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "rustchunk-flat-node-"));
  try {
    const f1 = path.join(tmpDir, "a.md");
    const f2 = path.join(tmpDir, "b.md");
    const f3 = path.join(tmpDir, "empty.md");
    await fs.writeFile(f1, "# One\n\nFirst paragraph.\n\nSecond paragraph.\n", "utf8");
    await fs.writeFile(f2, "# Two\n\nAnother file with سلام دنیا text.\n", "utf8");
    await fs.writeFile(f3, "", "utf8");
    const paths = [f1, f2, f3];

    for (const includeMetadata of [false, true]) {
      const opts = { maxTokens: 16, overlap: 0, minTokens: 0, mode: "markdown", includeMetadata };
      const flat = await chunkFilesFlat(paths, opts);
      const wrapped = await chunkFiles(paths, opts);

      assert.equal(flat.paths.length, paths.length);
      assert.equal(flat.bytes.length, paths.length);
      assert.equal(flat.fileOffsets.length, paths.length + 1);
      assert.equal(flat.fileOffsets[0], 0);
      assert.equal(flat.fileOffsets[paths.length], flat.starts.length);
      assert.equal(wrapped.length, paths.length);

      // Verify subarray views share the exact same underlying ArrayBuffer.
      assert.equal(wrapped[0].chunks.starts.buffer, wrapped[1].chunks.starts.buffer);
      assert.equal(wrapped[0].chunks.ends.buffer, wrapped[1].chunks.ends.buffer);
      assert.equal(wrapped[0].chunks.tokenLens.buffer, wrapped[1].chunks.tokenLens.buffer);
      assert.equal(wrapped[0].chunks.kinds.buffer, wrapped[1].chunks.kinds.buffer);

      for (let i = 0; i < paths.length; i++) {
        const lo = flat.fileOffsets[i];
        const hi = flat.fileOffsets[i + 1];
        assert.equal(wrapped[i].path, flat.paths[i]);
        assert.equal(wrapped[i].bytes, flat.bytes[i]);
        assert.deepEqual(wrapped[i].chunks.starts, flat.starts.subarray(lo, hi));
        assert.deepEqual(wrapped[i].chunks.ends, flat.ends.subarray(lo, hi));
        assert.deepEqual(wrapped[i].chunks.tokenLens, flat.tokenLens.subarray(lo, hi));
        assert.deepEqual(wrapped[i].chunks.kinds, flat.kinds.subarray(lo, hi));
        if (includeMetadata) {
          assert.deepEqual(wrapped[i].chunks.lineStarts, flat.lineStarts.subarray(lo, hi));
          assert.deepEqual(wrapped[i].chunks.lineEnds, flat.lineEnds.subarray(lo, hi));
          assert.deepEqual(wrapped[i].chunks.hashes, flat.hashes.subarray(lo, hi));
          assert.deepEqual(wrapped[i].chunks.headingPaths, flat.headingPaths.slice(lo, hi));
          assert.deepEqual(wrapped[i].chunks.symbols, flat.symbols.slice(lo, hi));
          assert.deepEqual(wrapped[i].chunks.parentSymbols, flat.parentSymbols.slice(lo, hi));
          assert.deepEqual(wrapped[i].chunks.tableHeaders, flat.tableHeaders.slice(lo, hi));
        } else {
          assert.equal(flat.lineStarts, undefined);
          assert.equal(wrapped[i].chunks.lineStarts, undefined);
        }
      }
      assert.equal(wrapped[2].chunks.starts.length, 0);

      const textFlat = await chunkFilesTextFlat(paths, opts);
      const textWrapped = await chunkFilesText(paths, opts);
      assert.equal(textFlat.chunks.length, flat.starts.length);
      assert.equal(textWrapped[0].starts.buffer, textWrapped[1].starts.buffer);
      for (let i = 0; i < paths.length; i++) {
        const lo = textFlat.fileOffsets[i];
        const hi = textFlat.fileOffsets[i + 1];
        assert.equal(textWrapped[i].length, hi - lo);
        assert.deepEqual(textWrapped[i].chunks, textFlat.chunks.slice(lo, hi));
      }
    }
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test("Buffer, Uint8Array, and string input parity including metadata", async () => {
  const buf = Buffer.from(MD_SAMPLE, "utf8");
  const u8 = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const opts = { maxTokens: 20, overlap: 4, minTokens: 0, mode: "markdown", includeMetadata: true };

  const rBuf = chunkOffsetsSync(buf, opts);
  const rU8 = chunkOffsetsSync(u8, opts);
  const rStr = chunkOffsetsSync(MD_SAMPLE, opts);
  const aBuf = await chunkOffsets(buf, opts);
  const aU8 = await chunkOffsets(u8, opts);
  const aStr = await chunkOffsets(MD_SAMPLE, opts);

  for (const r of [rU8, rStr, aBuf, aU8, aStr]) {
    assert.deepEqual(r.starts, rBuf.starts);
    assert.deepEqual(r.ends, rBuf.ends);
    assert.deepEqual(r.tokenLens, rBuf.tokenLens);
    assert.deepEqual(r.kinds, rBuf.kinds);
    assert.deepEqual(r.lineStarts, rBuf.lineStarts);
    assert.deepEqual(r.lineEnds, rBuf.lineEnds);
    assert.deepEqual(r.hashes, rBuf.hashes);
    assert.deepEqual(r.headingPaths, rBuf.headingPaths);
  }

  assert.deepEqual(chunkTextSync(u8, opts), chunkTextSync(buf, opts));
  assert.deepEqual(chunkTextSync(MD_SAMPLE, opts), chunkTextSync(buf, opts));
});
