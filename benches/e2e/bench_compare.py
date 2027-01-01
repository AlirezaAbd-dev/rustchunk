#!/usr/bin/env python3
"""Reproducible end-to-end benchmark harness for fastchunk."""

import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "release" / "fastchunk"


def make_datasets(base: Path) -> dict[str, Path]:
    datasets: dict[str, Path] = {}

    # 1. Multilingual Markdown (English + Persian UTF-8)
    md_path = base / "multilingual.md"
    unit = (
        "# Section Title\n\n"
        "Zero-copy chunking with SIMD newline scanning and Structure-of-Arrays layout.\n\n"
        "این یک متن آزمایشی فارسی برای سنجش دقت و سرعت اسکن کاراکترهای چندبایتی UTF-8 است.\n\n"
        "```rust\nfn process(input: &[u8]) -> usize { input.len() }\n```\n\n"
    )
    md_path.write_text(unit * 40_000, encoding="utf-8")
    datasets["multilingual_md"] = md_path

    # 2. Synthetic multi-file small corpus (hybrid I/O test)
    small_dir = base / "small_files"
    small_dir.mkdir(parents=True, exist_ok=True)
    small_unit = "# Doc\n\nSmall file payload for hybrid read vs mmap testing.\n\n" * 60
    for i in range(2_000):
        (small_dir / f"doc_{i:04d}.md").write_text(small_unit, encoding="utf-8")
    datasets["small_2k_files"] = small_dir

    # 3. Synthetic code corpus (AST chunker test)
    code_dir = base / "code_repo"
    code_dir.mkdir(parents=True, exist_ok=True)
    rs_unit = "pub fn compute_v{idx}(x: u64) -> u64 {{ x.wrapping_mul(31).wrapping_add({idx}) }}\n\n"
    for i in range(50):
        body = "".join(rs_unit.format(idx=j) for j in range(100))
        (code_dir / f"mod_{i:02d}.rs").write_text(body, encoding="utf-8")
    datasets["code_50_rs"] = code_dir

    return datasets


def run_fastchunk(name: str, target: Path) -> None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(BIN), str(target), "--format", "stats"],
        capture_output=True,
        text=True,
        check=True,
    )
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"\n=== fastchunk [{name}] (wall: {dt:.2f} ms) ===")
    print(proc.stdout.strip())


def main() -> None:
    if not BIN.exists():
        raise SystemExit(f"Release binary not found at {BIN}. Run: cargo build --release --workspace")

    with tempfile.TemporaryDirectory(prefix="fastchunk_bench_") as tmp:
        datasets = make_datasets(Path(tmp))
        for name, path in datasets.items():
            run_fastchunk(name, path)


if __name__ == "__main__":
    main()
