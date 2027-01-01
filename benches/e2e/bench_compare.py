#!/usr/bin/env python3
"""Reproducible end-to-end competitor benchmark harness for rustchunk.

Each engine+mode runs in a freshly spawned Python subprocess that imports only
the single target library and reads corpora from disk. Peak RSS is captured
directly from the OS via `/usr/bin/time -f "%M"` (fallback: `RUSAGE_SELF`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

WARMUP_RUNS = 1
TIMED_RUNS = 5
MAX_TOKENS = 512
OVERLAP_TOKENS = 64

INSTALL_HINTS = {
    "rustchunk": "cd bindings/python && maturin develop --release",
    "chonkie": "pip install 'chonkie[code]'",
    "langchain-text-splitters": "pip install langchain-text-splitters tiktoken",
    "llama-index-core": "pip install llama-index-core",
}

CODE_LANG_MAP = {
    ".py": ("python", "python"),
    ".ts": ("ts", "typescript"),
    ".rs": ("rust", "rust"),
    ".go": ("go", "go"),
    ".js": ("js", "javascript"),
    ".java": ("java", "java"),
    ".c": ("c", "c"),
    ".cpp": ("cpp", "cpp"),
    ".cs": ("csharp", "csharp"),
}


def build_multilingual_markdown(target_bytes: int = 20 * 1024 * 1024) -> str:
    unit = (
        "# Section Title\n\n"
        "Zero-copy chunking with SIMD newline scanning and Structure-of-Arrays layout "
        "keeps memory bandwidth near hardware limits without allocating per-token strings.\n\n"
        "این یک متن آزمایشی فارسی برای سنجش دقت و سرعت اسکن کاراکترهای چندبایتی UTF-8 است.\n\n"
        "```rust\n"
        "pub fn process(input: &[u8]) -> usize {\n"
        "    input.iter().filter(|&&b| b == b'\\n').count()\n"
        "}\n"
        "```\n\n"
    )
    repeats = max(1, target_bytes // len(unit.encode("utf-8")))
    return unit * repeats


def build_multilang_code(code_dir: Path, files_per_lang: int = 4, file_bytes: int = 280 * 1024) -> list[str]:
    """Generate 36 realistic code files (~280 KiB each, ~10 MiB total across 9 languages).

    Covers all 9 AST languages supported by both `chonkie` and `langchain` (Python,
    TypeScript, Rust, Go, JavaScript, Java, C, C++, C#). Ruby is omitted from Corpus B
    because `chonkie 2.0.0` does not support `language="ruby"`.

    Keeping each file well under `DEFAULT_MAX_AST_BYTES` (2 MiB) ensures `AstSplitter`
    genuinely parses every file with `tree-sitter` rather than falling back to `TextSplitter`.
    """
    templates = [
        (
            "py",
            "def compute_py_{i}(x: int, y: int) -> int:\n"
            "    \"\"\"Deterministic numeric helper.\"\"\"\n"
            "    return ((x * 31) + y + {i}) & 0xFFFF_FFFF\n\n",
            "",
        ),
        (
            "ts",
            "export function computeTs{i}(x: number, y: number): number {{\n"
            "  return ((x * 31) + y + {i}) >>> 0;\n"
            "}}\n\n",
            "",
        ),
        (
            "rs",
            "pub fn compute_rs_{i}(x: u64, y: u64) -> u64 {{\n"
            "    x.wrapping_mul(31).wrapping_add(y).wrapping_add({i})\n"
            "}}\n\n",
            "",
        ),
        (
            "go",
            "func computeGo{i}(x, y uint64) uint64 {{\n"
            "    return x*31 + y + {i}\n"
            "}}\n\n",
            "package main\n\n",
        ),
        (
            "js",
            "export function computeJs{i}(x, y) {{\n"
            "  return ((x * 31) + y + {i}) >>> 0;\n"
            "}}\n\n",
            "",
        ),
        (
            "java",
            "public class Calc{i} {{\n"
            "  public int compute(int x, int y) {{ return x * 31 + y + {i}; }}\n"
            "}}\n\n",
            "",
        ),
        (
            "c",
            "int compute_c_{i}(int x, int y) {{\n"
            "    return x * 31 + y + {i};\n"
            "}}\n\n",
            "",
        ),
        (
            "cpp",
            "int compute_cpp_{i}(int x, int y) {{\n"
            "    return x * 31 + y + {i};\n"
            "}}\n\n",
            "",
        ),
        (
            "cs",
            "public class Calc{i} {{\n"
            "  public int Compute(int x, int y) => x * 31 + y + {i};\n"
            "}}\n\n",
            "",
        ),
    ]

    code_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for ext, tmpl, header in templates:
        sample_len = len(tmpl.format(i=100).encode("utf-8"))
        funcs_per_file = max(1, file_bytes // sample_len)
        body = header + "".join(tmpl.format(i=j) for j in range(funcs_per_file))
        for fidx in range(files_per_lang):
            p = code_dir / f"module_{ext}_{fidx:02d}.{ext}"
            p.write_text(body, encoding="utf-8")
            paths.append(str(p))
    return paths


def build_small_files(base: Path, count: int = 5_000, approx_bytes: int = 4 * 1024) -> list[str]:
    unit = (
        "# Document\n\n"
        "Small file payload for hybrid buffered read vs mmap and Rayon scaling.\n\n"
        "متن کوتاه فارسی برای بررسی چندزبانگی در پردازش دسته‌ای فایل‌ها.\n\n"
    )
    reps = max(1, approx_bytes // len(unit.encode("utf-8")))
    body = unit * reps
    base.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for i in range(count):
        p = base / f"doc_{i:04d}.md"
        p.write_text(body, encoding="utf-8")
        paths.append(str(p))
    return paths


def pkg_version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "not installed"


def get_peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def verify_chunks_utf8(chunks: list[str]) -> int:
    if not chunks:
        raise AssertionError("engine produced 0 chunks")
    for c in chunks:
        if not isinstance(c, str):
            c.encode("utf-8")
    return len(chunks)


def run_worker(engine_id: str, corpus_dir: Path) -> None:
    if engine_id.startswith("rustchunk:"):
        import rustchunk

        # Preload in-memory corpora (A & B) outside the timed loop.
        md_bytes = (corpus_dir / "multilingual.md").read_bytes() if engine_id.endswith(":md") else b""
        md_text = (corpus_dir / "multilingual.md").read_text(encoding="utf-8") if (engine_id.startswith("rustchunk:text:") and engine_id.endswith(":md")) else ""
        code_paths = json.loads((corpus_dir / "code_paths.json").read_text(encoding="utf-8")) if engine_id.endswith(":code") else []
        small_paths = json.loads((corpus_dir / "small_paths.json").read_text(encoding="utf-8")) if engine_id.endswith(":small") else []

        def bench_fn() -> tuple[int, int]:
            if engine_id == "rustchunk:offsets:heuristic:md":
                res = rustchunk.chunk_offsets(
                    md_bytes, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, mode="markdown", tokenizer="heuristic"
                )
                return len(res), len(md_bytes)
            if engine_id == "rustchunk:offsets:cl100k:md":
                res = rustchunk.chunk_offsets(
                    md_bytes, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, mode="markdown", tokenizer="cl100k"
                )
                return len(res), len(md_bytes)
            if engine_id == "rustchunk:bytes:heuristic:md":
                chunks = rustchunk.chunk_text_bytes(
                    md_bytes, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, mode="markdown", tokenizer="heuristic"
                )
                return len(chunks), len(md_bytes)
            if engine_id == "rustchunk:text:heuristic:md":
                chunks = rustchunk.chunk_text(
                    md_text, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, mode="markdown", tokenizer="heuristic"
                )
                return verify_chunks_utf8(chunks), len(md_bytes)
            if engine_id == "rustchunk:text:cl100k:md":
                chunks = rustchunk.chunk_text(
                    md_text, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, mode="markdown", tokenizer="cl100k"
                )
                return verify_chunks_utf8(chunks), len(md_bytes)
            if engine_id == "rustchunk:text_mode:heuristic:code":
                # Apples-to-apples non-AST baseline (matches chonkie 2.0.0 / langchain).
                results = rustchunk.chunk_files(
                    code_paths, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, tokenizer="heuristic"
                ) if False else None
                del results
                # Note: preloaded in-memory loop across the 40 code files.
                total_chunks = 0
                total_bytes = 0
                for _, raw in code_bytes_cache:
                    res = rustchunk.chunk_offsets(
                        raw, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, mode="text", tokenizer="heuristic"
                    )
                    total_chunks += len(res)
                    total_bytes += len(raw)
                return total_chunks, total_bytes
            if engine_id == "rustchunk:ast:heuristic:code":
                results = rustchunk.chunk_files(
                    code_paths, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, tokenizer="heuristic"
                )
                return sum(len(r.chunks) for r in results), sum(r.bytes for r in results)
            if engine_id == "rustchunk:ast:cl100k:code":
                results = rustchunk.chunk_files(
                    code_paths, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, tokenizer="cl100k"
                )
                return sum(len(r.chunks) for r in results), sum(r.bytes for r in results)
            if engine_id == "rustchunk:files:heuristic:small":
                results = rustchunk.chunk_files(
                    small_paths, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, tokenizer="heuristic"
                )
                return sum(len(r.chunks) for r in results), sum(r.bytes for r in results)
            if engine_id == "rustchunk:files:cl100k:small":
                results = rustchunk.chunk_files(
                    small_paths, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, tokenizer="cl100k"
                )
                return sum(len(r.chunks) for r in results), sum(r.bytes for r in results)
            raise ValueError(f"unknown engine_id: {engine_id}")

        code_bytes_cache = [(Path(p).suffix, Path(p).read_bytes()) for p in code_paths] if engine_id == "rustchunk:text_mode:heuristic:code" else []

    elif engine_id.startswith("chonkie:"):
        from chonkie import CodeChunker, RecursiveChunker

        md_text = (corpus_dir / "multilingual.md").read_text(encoding="utf-8") if engine_id.endswith(":md") else ""
        md_bytes_len = len(md_text.encode("utf-8")) if md_text else 0
        code_cache = (
            [(Path(p).suffix, Path(p).read_text(encoding="utf-8")) for p in json.loads((corpus_dir / "code_paths.json").read_text(encoding="utf-8"))]
            if engine_id.endswith(":code")
            else []
        )
        code_bytes_len = sum(len(t.encode("utf-8")) for _, t in code_cache)

        def bench_fn() -> tuple[int, int]:
            if engine_id == "chonkie:recursive:char:md":
                chunker = RecursiveChunker(tokenizer="character", chunk_size=MAX_TOKENS * 4)
                chunks = chunker.chunk(md_text)
                return len(chunks), md_bytes_len
            if engine_id == "chonkie:recursive:cl100k:md":
                chunker = RecursiveChunker(tokenizer="cl100k_base", chunk_size=MAX_TOKENS)
                chunks = chunker.chunk(md_text)
                return len(chunks), md_bytes_len
            if engine_id == "chonkie:code:char:code":
                chunkers = {
                    ext: CodeChunker(language=lang_pair[1], tokenizer="character", chunk_size=MAX_TOKENS * 4)
                    for ext, lang_pair in CODE_LANG_MAP.items()
                }
                total_chunks = 0
                for ext, text in code_cache:
                    total_chunks += len(chunkers[ext].chunk(text))
                return total_chunks, code_bytes_len
            raise ValueError(f"unknown engine_id: {engine_id}")

    elif engine_id.startswith("langchain:"):
        from langchain_text_splitters import (
            Language,
            MarkdownTextSplitter,
            RecursiveCharacterTextSplitter,
        )

        lang_enum = {
            ".py": Language.PYTHON,
            ".ts": Language.TS,
            ".rs": Language.RUST,
            ".go": Language.GO,
            ".js": Language.JS,
            ".java": Language.JAVA,
            ".c": Language.C,
            ".cpp": Language.CPP,
            ".cs": Language.CSHARP,
        }
        md_text = (corpus_dir / "multilingual.md").read_text(encoding="utf-8") if engine_id.endswith(":md") else ""
        md_bytes_len = len(md_text.encode("utf-8")) if md_text else 0
        code_cache = (
            [(Path(p).suffix, Path(p).read_text(encoding="utf-8")) for p in json.loads((corpus_dir / "code_paths.json").read_text(encoding="utf-8"))]
            if engine_id.endswith(":code")
            else []
        )
        code_bytes_len = sum(len(t.encode("utf-8")) for _, t in code_cache)
        small_paths = json.loads((corpus_dir / "small_paths.json").read_text(encoding="utf-8")) if engine_id.endswith(":small") else []

        def bench_fn() -> tuple[int, int]:
            if engine_id == "langchain:md:char:md":
                splitter = MarkdownTextSplitter(chunk_size=MAX_TOKENS * 4, chunk_overlap=OVERLAP_TOKENS * 4)
                chunks = splitter.split_text(md_text)
                return verify_chunks_utf8(chunks), md_bytes_len
            if engine_id == "langchain:md:cl100k:md":
                splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    encoding_name="cl100k_base", chunk_size=MAX_TOKENS, chunk_overlap=OVERLAP_TOKENS
                )
                chunks = splitter.split_text(md_text)
                return verify_chunks_utf8(chunks), md_bytes_len
            if engine_id == "langchain:lang:char:code":
                splitters = {
                    ext: RecursiveCharacterTextSplitter.from_language(
                        language=lang, chunk_size=MAX_TOKENS * 4, chunk_overlap=OVERLAP_TOKENS * 4
                    )
                    for ext, lang in lang_enum.items()
                }
                total_chunks = 0
                for ext, text in code_cache:
                    total_chunks += verify_chunks_utf8(splitters[ext].split_text(text))
                return total_chunks, code_bytes_len
            if engine_id == "langchain:files:char:small":
                splitter = MarkdownTextSplitter(chunk_size=MAX_TOKENS * 4, chunk_overlap=OVERLAP_TOKENS * 4)
                total_chunks = 0
                total_bytes = 0
                for p in small_paths:
                    text = Path(p).read_text(encoding="utf-8")
                    total_chunks += verify_chunks_utf8(splitter.split_text(text))
                    total_bytes += len(text.encode("utf-8"))
                return total_chunks, total_bytes
            raise ValueError(f"unknown engine_id: {engine_id}")

    elif engine_id.startswith("llama_index:"):
        from llama_index.core.node_parser import CodeSplitter, SentenceSplitter

        md_text = (corpus_dir / "multilingual.md").read_text(encoding="utf-8") if engine_id.endswith(":md") else ""
        md_bytes_len = len(md_text.encode("utf-8")) if md_text else 0
        code_cache = (
            [(Path(p).suffix, Path(p).read_text(encoding="utf-8")) for p in json.loads((corpus_dir / "code_paths.json").read_text(encoding="utf-8"))]
            if engine_id.endswith(":code")
            else []
        )
        code_bytes_len = sum(len(t.encode("utf-8")) for _, t in code_cache)

        def bench_fn() -> tuple[int, int]:
            if engine_id == "llama_index:sentence:md":
                splitter = SentenceSplitter(chunk_size=MAX_TOKENS, chunk_overlap=OVERLAP_TOKENS)
                chunks = splitter.split_text(md_text)
                return verify_chunks_utf8(chunks), md_bytes_len
            if engine_id == "llama_index:code:code":
                splitters = {
                    ext: CodeSplitter(language=lang_pair[1], max_chars=MAX_TOKENS * 4)
                    for ext, lang_pair in CODE_LANG_MAP.items()
                }
                total_chunks = 0
                for ext, text in code_cache:
                    total_chunks += verify_chunks_utf8(splitters[ext].split_text(text))
                return total_chunks, code_bytes_len
            raise ValueError(f"unknown engine_id: {engine_id}")
    else:
        raise ValueError(f"unknown engine_id: {engine_id}")

    for _ in range(WARMUP_RUNS):
        bench_fn()

    times_ms: list[float] = []
    chunks = 0
    total_bytes = 0
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        chunks, total_bytes = bench_fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = statistics.median(times_ms)
    mib_s = (total_bytes / (1024.0 * 1024.0)) / max(median_ms / 1000.0, 1e-9)
    print(
        json.dumps(
            {
                "engine": engine_id,
                "median_ms": median_ms,
                "mib_s": mib_s,
                "chunks": chunks,
                "bytes": total_bytes,
                "peak_rss_mib": get_peak_rss_mib(),
            }
        )
    )


def module_available(mod: str) -> bool:
    # Use find_spec so the parent process never imports benchmarked libraries
    # and never pollutes child Peak RSS measurements.
    try:
        return importlib.util.find_spec(mod) is not None
    except ModuleNotFoundError:
        return False


def print_table(corpus_name: str, rows: list[dict]) -> None:
    if not rows:
        return
    slowest_ms = max(r["median_ms"] for r in rows)
    print(f"\n### {corpus_name}\n")
    print("| Engine | Median (ms) | Throughput (MiB/s) | Speedup vs Slowest | Chunks | Peak RSS (MiB) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(rows, key=lambda x: x["median_ms"]):
        speedup = slowest_ms / max(r["median_ms"], 1e-9)
        print(
            f"| `{r['engine']}` | {r['median_ms']:.2f} | {r['mib_s']:.2f} | "
            f"{speedup:.1f}x | {r['chunks']} | {r['peak_rss_mib']:.1f} |"
        )


def run_isolated_worker(engine_id: str, corpus_dir: Path, time_bin: str | None) -> dict | None:
    cmd = [sys.executable, __file__, "--worker", engine_id, "--corpus-dir", str(corpus_dir)]
    rss_file: Path | None = None
    if time_bin is not None:
        rss_file = corpus_dir / "last_rss.txt"
        cmd = [time_bin, "-f", "%M", "-o", str(rss_file), *cmd]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit {proc.returncode}"
        print(f"\n> warning: `{engine_id}` failed: {msg}")
        return None

    row = json.loads(proc.stdout.strip().splitlines()[-1])
    if rss_file is not None and rss_file.exists():
        raw = rss_file.read_text(encoding="utf-8").strip().splitlines()
        if raw and raw[-1].isdigit():
            row["peak_rss_mib"] = int(raw[-1]) / 1024.0
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E competitor benchmark for rustchunk")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--corpus-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, Path(args.corpus_dir))
        return

    avail = {
        "rustchunk": module_available("rustchunk"),
        "chonkie": module_available("chonkie"),
        "langchain-text-splitters": module_available("langchain_text_splitters"),
        "llama-index-core": module_available("llama_index.core"),
    }
    time_bin = shutil.which("/usr/bin/time") or shutil.which("time")

    print("## Environment\n")
    print(f"- **OS**: {platform.platform()}")
    print(f"- **CPU**: {platform.processor() or platform.machine()} ({os.cpu_count()} logical cores)")
    print(f"- **Python**: {platform.python_version()}")
    print(f"- **RSS Probe**: `{time_bin} -f %M`" if time_bin else "- **RSS Probe**: `resource.getrusage(RUSAGE_SELF)`")
    for name in ["rustchunk", "numpy", "tiktoken", "chonkie", "langchain-text-splitters", "llama-index-core"]:
        print(f"- **{name}**: {pkg_version(name)}")

    missing = [k for k, ok in avail.items() if not ok]
    if missing:
        print("\nSkipped unavailable competitors (install to include):")
        for k in missing:
            print(f"- `{k}`: `{INSTALL_HINTS[k]}`")

    with tempfile.TemporaryDirectory(prefix="rustchunk_e2e_") as tmp:
        corpus_dir = Path(tmp)
        print("\nGenerating deterministic corpora...")
        (corpus_dir / "multilingual.md").write_text(build_multilingual_markdown(), encoding="utf-8")

        code_paths = build_multilang_code(corpus_dir / "code")
        (corpus_dir / "code_paths.json").write_text(json.dumps(code_paths), encoding="utf-8")

        small_paths = build_small_files(corpus_dir / "small_files")
        (corpus_dir / "small_paths.json").write_text(json.dumps(small_paths), encoding="utf-8")

        corpora: list[tuple[str, list[tuple[str, str]]]] = [
            (
                "Corpus A — Multilingual Markdown (~20 MiB, in-memory)",
                [
                    ("rustchunk", "rustchunk:offsets:heuristic:md"),
                    ("rustchunk", "rustchunk:bytes:heuristic:md"),
                    ("rustchunk", "rustchunk:text:heuristic:md"),
                    ("rustchunk", "rustchunk:offsets:cl100k:md"),
                    ("rustchunk", "rustchunk:text:cl100k:md"),
                    ("chonkie", "chonkie:recursive:char:md"),
                    ("chonkie", "chonkie:recursive:cl100k:md"),
                    ("langchain-text-splitters", "langchain:md:char:md"),
                    ("langchain-text-splitters", "langchain:md:cl100k:md"),
                    ("llama-index-core", "llama_index:sentence:md"),
                ],
            ),
            (
                "Corpus B — Multi-Language Code (36 × ~280 KiB ≈ 10 MiB, 9 languages, in-memory)",
                [
                    ("rustchunk", "rustchunk:text_mode:heuristic:code"),
                    ("rustchunk", "rustchunk:ast:heuristic:code"),
                    ("rustchunk", "rustchunk:ast:cl100k:code"),
                    ("chonkie", "chonkie:code:char:code"),
                    ("langchain-text-splitters", "langchain:lang:char:code"),
                    ("llama-index-core", "llama_index:code:code"),
                ],
            ),
            (
                "Corpus C — Many Small Files (5,000 × ~4 KiB ≈ 20 MiB, disk I/O)",
                [
                    ("rustchunk", "rustchunk:files:heuristic:small"),
                    ("rustchunk", "rustchunk:files:cl100k:small"),
                    ("langchain-text-splitters", "langchain:files:char:small"),
                ],
            ),
        ]

        for corpus_name, entries in corpora:
            rows: list[dict] = []
            for pkg, engine_id in entries:
                if not avail.get(pkg, False):
                    continue
                row = run_isolated_worker(engine_id, corpus_dir, time_bin)
                if row is not None:
                    rows.append(row)
            print_table(corpus_name, rows)


if __name__ == "__main__":
    main()
