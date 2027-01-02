#!/usr/bin/env node
/**
 * Reproducible end-to-end Node.js benchmark harness for rustchunk.
 *
 * Each engine + corpus runs in an isolated Node.js child process with Peak RSS
 * measured via `/usr/bin/time -f %M` (fallback: `process.memoryUsage().rss`).
 * Reports Median (ms), Throughput (MiB/s), Chunks, and Peak RSS (MiB).
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const NODE_BINDING_PATH = path.join(REPO_ROOT, "bindings", "node", "index.mjs");

const WARMUP_RUNS = 1;
const TIMED_RUNS = 5;
const MAX_TOKENS = 512;
const OVERLAP_TOKENS = 64;

function buildMultilingualMarkdown(targetBytes = 20 * 1024 * 1024) {
  const unit =
    "# Section Title\n\n" +
    "Zero-copy chunking with SIMD newline scanning and Structure-of-Arrays layout " +
    "keeps memory bandwidth near hardware limits without allocating per-token strings.\n\n" +
    "این یک متن آزمایشی فارسی برای سنجش دقت و سرعت اسکن کاراکترهای چندبایتی UTF-8 است.\n\n" +
    "```rust\n" +
    "pub fn process(input: &[u8]) -> usize {\n" +
    "    input.iter().filter(|&&b| b == b'\\n').count()\n" +
    "}\n" +
    "```\n\n";
  const unitBytes = Buffer.byteLength(unit, "utf8");
  const repeats = Math.max(1, Math.floor(targetBytes / unitBytes));
  return unit.repeat(repeats);
}

function buildSmallFiles(dir, count = 5000, approxBytes = 4096) {
  fs.mkdirSync(dir, { recursive: true });
  const unit =
    "# Doc Note\n\nFast parallel file chunking with mmap threshold and Rayon work-stealing.\n\n";
  const body = unit.repeat(Math.max(1, Math.floor(approxBytes / Buffer.byteLength(unit, "utf8"))));
  const paths = [];
  for (let i = 0; i < count; i++) {
    const p = path.join(dir, `doc_${i}.md`);
    fs.writeFileSync(p, body, "utf8");
    paths.push(p);
  }
  return paths;
}

function buildMultiLangCode(dir, filesPerLang = 4, targetBytes = 280 * 1024) {
  fs.mkdirSync(dir, { recursive: true });
  const templates = [
    ["py", (i) => `def compute_py_${i}(x: int, y: int) -> int:\n    """Deterministic helper."""\n    return ((x * 31) + y + ${i}) & 0xFFFF_FFFF\n\n`],
    ["ts", (i) => `export function computeTs${i}(x: number, y: number): number {\n  return ((x * 31) + y + ${i}) >>> 0;\n}\n\n`],
    ["rs", (i) => `pub fn compute_rs_${i}(x: u64, y: u64) -> u64 {\n    x.wrapping_mul(31).wrapping_add(y).wrapping_add(${i})\n}\n\n`],
    ["go", (i) => `func computeGo${i}(x, y uint64) uint64 {\n\treturn x*31 + y + ${i}\n}\n\n`],
    ["js", (i) => `export function computeJs${i}(x, y) {\n  return ((x * 31) + y + ${i}) >>> 0;\n}\n\n`],
    ["java", (i) => `class Helper${i} {\n  static int compute(int x, int y) { return x * 31 + y + ${i}; }\n}\n\n`],
    ["c", (i) => `int compute_c_${i}(int x, int y) {\n  return x * 31 + y + ${i};\n}\n\n`],
    ["cpp", (i) => `inline int compute_cpp_${i}(int x, int y) {\n  return x * 31 + y + ${i};\n}\n\n`],
    ["cs", (i) => `public static class Helper${i} {\n  public static int Compute(int x, int y) => x * 31 + y + ${i};\n}\n\n`],
  ];
  const paths = [];
  for (const [ext, fn] of templates) {
    let text = ext === "go" ? "package bench\n\n" : "";
    let i = 0;
    while (Buffer.byteLength(text, "utf8") < targetBytes) {
      text += fn(i++);
    }
    for (let f = 0; f < filesPerLang; f++) {
      const p = path.join(dir, `file_${ext}_${f}.${ext}`);
      fs.writeFileSync(p, text, "utf8");
      paths.push(p);
    }
  }
  return paths;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function workerMain(job) {
  return import(NODE_BINDING_PATH).then(async (rc) => {
    const jsRecursiveSplit = (text, maxChars = 2048, overlapChars = 256) => {
      const chunks = [];
      let pos = 0;
      const len = text.length;
      while (pos < len) {
        let end = Math.min(len, pos + maxChars);
        if (end < len) {
          const nl = text.lastIndexOf("\n\n", end);
          if (nl > pos + maxChars / 4) {
            end = nl + 2;
          } else {
            const sp = text.lastIndexOf(" ", end);
            if (sp > pos + maxChars / 4) end = sp + 1;
          }
        }
        chunks.push(text.slice(pos, end));
        if (end >= len) break;
        pos = Math.max(pos + 1, end - overlapChars);
      }
      return chunks;
    };

    // Preload in-memory corpora and path lists outside the timed loop (matches bench_compare.py).
    const mdBuf = fs.readFileSync(job.mdPath);
    const mdText = mdBuf.toString("utf8");
    const smallPaths = JSON.parse(fs.readFileSync(job.smallListPath, "utf8"));
    const codePaths = JSON.parse(fs.readFileSync(job.codeListPath, "utf8"));

    const run = async () => {
      switch (job.id) {
        case "a_offsets_buf": {
          const r = rc.chunkOffsetsSync(mdBuf, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "markdown",
            tokenizer: "heuristic",
          });
          return r.starts.length;
        }
        case "a_offsets_str": {
          const r = rc.chunkOffsetsSync(mdText, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "markdown",
            tokenizer: "heuristic",
          });
          return r.starts.length;
        }
        case "a_offsets_meta": {
          const r = rc.chunkOffsetsSync(mdBuf, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "markdown",
            tokenizer: "heuristic",
            includeMetadata: true,
          });
          return r.starts.length;
        }
        case "a_text": {
          const r = rc.chunkTextSync(mdBuf, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "markdown",
            tokenizer: "heuristic",
          });
          return r.length;
        }
        case "a_js_baseline": {
          return jsRecursiveSplit(mdText, 2048, 256).length;
        }
        case "b_files": {
          const res = await rc.chunkFiles(smallPaths, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "auto",
            tokenizer: "heuristic",
          });
          return res.reduce((acc, f) => acc + f.chunks.starts.length, 0);
        }
        case "b_files_flat": {
          const res = await rc.chunkFilesFlat(smallPaths, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "auto",
            tokenizer: "heuristic",
          });
          return res.starts.length;
        }
        case "b_files_text_meta": {
          const res = await rc.chunkFilesText(smallPaths, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "auto",
            tokenizer: "heuristic",
            includeMetadata: true,
          });
          return res.reduce((acc, f) => acc + f.length, 0);
        }
        case "b_js_baseline": {
          let total = 0;
          for (const p of smallPaths) {
            total += jsRecursiveSplit(fs.readFileSync(p, "utf8"), 2048, 256).length;
          }
          return total;
        }
        case "c_code_text": {
          const res = await rc.chunkFiles(codePaths, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "text",
            tokenizer: "heuristic",
          });
          return res.reduce((acc, f) => acc + f.chunks.starts.length, 0);
        }
        case "c_code_ast_meta": {
          const res = await rc.chunkFiles(codePaths, {
            maxTokens: MAX_TOKENS,
            overlap: OVERLAP_TOKENS,
            mode: "auto",
            tokenizer: "heuristic",
            includeMetadata: true,
          });
          return res.reduce((acc, f) => acc + f.chunks.starts.length, 0);
        }
        default:
          throw new Error(`Unknown job id: ${job.id}`);
      }
    };

    const timed = async (label) => {
      let chunks = 0;
      const times = [];
      for (let i = 0; i < WARMUP_RUNS; i++) chunks = await run();
      for (let i = 0; i < TIMED_RUNS; i++) {
        const t0 = performance.now();
        chunks = await run();
        times.push(performance.now() - t0);
      }
      const rssMib = process.memoryUsage().rss / (1024 * 1024);
      console.log(JSON.stringify({ label, medianMs: median(times), chunks, rssMib }));
    };

    return timed(job.id);
  });
}

function runSubprocess(job) {
  const hasTime = fs.existsSync("/usr/bin/time");
  const cmd = hasTime ? "/usr/bin/time" : process.execPath;
  const args = hasTime
    ? ["-f", "%M", process.execPath, __filename, "--worker", JSON.stringify(job)]
    : [__filename, "--worker", JSON.stringify(job)];

  const res = spawnSync(cmd, args, { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
  if (res.status !== 0) {
    throw new Error(`Worker ${job.id} failed:\n${res.stderr}\n${res.stdout}`);
  }
  const line = res.stdout.trim().split("\n").pop();
  const parsed = JSON.parse(line);
  if (hasTime) {
    const lastErr = res.stderr.trim().split("\n").pop();
    const kb = Number.parseFloat(lastErr);
    if (Number.isFinite(kb) && kb > 0) {
      parsed.rssMib = kb / 1024;
    }
  }
  return parsed;
}

function printTable(title, rows, totalBytes) {
  const mib = totalBytes / (1024 * 1024);
  console.log(`\n### ${title} (${mib.toFixed(1)} MiB)\n`);
  console.log("| Engine | Median (ms) | Throughput (MiB/s) | Chunks | Peak RSS (MiB) |");
  console.log("| :--- | ---: | ---: | ---: | ---: |");
  for (const r of rows) {
    const thr = mib / (r.medianMs / 1000);
    console.log(
      `| \`${r.name}\` | ${r.medianMs.toFixed(2)} | ${thr.toFixed(2)} | ${r.chunks} | ${r.rssMib.toFixed(1)} |`,
    );
  }
}

async function main() {
  const workerIdx = process.argv.indexOf("--worker");
  if (workerIdx !== -1) {
    const job = JSON.parse(process.argv[workerIdx + 1]);
    await workerMain(job);
    return;
  }

  console.log(`Node ${process.version} | ${os.platform()} ${os.arch()} (${os.cpus().length} cores)`);
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "rustchunk-node-bench-"));
  try {
    const mdPath = path.join(tmpDir, "corpus_a.md");
    const mdText = buildMultilingualMarkdown();
    fs.writeFileSync(mdPath, mdText, "utf8");
    const mdBytes = fs.statSync(mdPath).size;

    const smallDir = path.join(tmpDir, "small_files");
    const smallPaths = buildSmallFiles(smallDir);
    const smallListPath = path.join(tmpDir, "small_paths.json");
    fs.writeFileSync(smallListPath, JSON.stringify(smallPaths), "utf8");
    const smallBytes = smallPaths.reduce((acc, p) => acc + fs.statSync(p).size, 0);

    const codeDir = path.join(tmpDir, "code_files");
    const codePaths = buildMultiLangCode(codeDir);
    const codeListPath = path.join(tmpDir, "code_paths.json");
    fs.writeFileSync(codeListPath, JSON.stringify(codePaths), "utf8");
    const codeBytes = codePaths.reduce((acc, p) => acc + fs.statSync(p).size, 0);

    const baseJob = { mdPath, smallListPath, codeListPath };

    const corpusA = [
      ["rustchunk:chunkOffsetsSync (Buffer, zero-copy)", "a_offsets_buf"],
      ["rustchunk:chunkOffsetsSync (string, UTF-16->UTF-8)", "a_offsets_str"],
      ["rustchunk:chunkOffsetsSync (Buffer + metadata)", "a_offsets_meta"],
      ["rustchunk:chunkTextSync (Buffer)", "a_text"],
      ["js:recursive:char:md (baseline)", "a_js_baseline"],
    ].map(([name, id]) => ({ name, ...runSubprocess({ ...baseJob, id }) }));

    const corpusB = [
      ["rustchunk:chunkFilesFlat (packed CSR)", "b_files_flat"],
      ["rustchunk:chunkFiles (offsets, subarray views)", "b_files"],
      ["rustchunk:chunkFilesText (single-pass + meta)", "b_files_text_meta"],
      ["js:fs+recursive:char (baseline)", "b_js_baseline"],
    ].map(([name, id]) => ({ name, ...runSubprocess({ ...baseJob, id }) }));

    const corpusC = [
      ["rustchunk:chunkFiles (text mode, non-AST)", "c_code_text"],
      ["rustchunk:chunkFiles (tree-sitter AST + meta)", "c_code_ast_meta"],
    ].map(([name, id]) => ({ name, ...runSubprocess({ ...baseJob, id }) }));

    printTable("Corpus A — Multilingual Markdown (in-memory)", corpusA, mdBytes);
    printTable("Corpus B — 5,000 Small Files (disk I/O)", corpusB, smallBytes);
    printTable("Corpus C — Multi-Language Code (9 languages)", corpusC, codeBytes);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
