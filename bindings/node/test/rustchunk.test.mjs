import assert from "node:assert/strict";
import fsSync from "node:fs";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { createRequire } from "node:module";

import {
  chunkFiles,
  chunkFilesText,
  chunkOffsets,
  chunkOffsetsSync,
  chunkTextSync,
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
  assert.equal(typeof cjs.chunkFilesText, "function");
  assert.equal(typeof chunkOffsetsSync, "function");
  assert.equal(typeof chunkTextSync, "function");
  assert.equal(typeof chunkOffsets, "function");
  assert.equal(typeof chunkFiles, "function");
  assert.equal(typeof chunkFilesText, "function");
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
