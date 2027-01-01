from __future__ import annotations

import ctypes
import gc
from pathlib import Path

import pytest

import rustchunk

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import tiktoken

    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


MD_SAMPLE = (
    "# Heading One\n\n"
    "RustChunk uses SIMD newline scanning and zero-copy offsets.\n\n"
    "```rust\n"
    "fn main() {\n"
    "    println!(\"hello\");\n"
    "}\n"
    "```\n\n"
    "این یک متن فارسی آزمایشی با ایموجی 🚀 و کاراکترهای چندبایتی است.\n\n"
    "## Second Section\n\n"
    "Another paragraph for chunk boundary testing.\n"
)

PY_SAMPLE = (
    "def alpha(x: int) -> int:\n"
    "    return x + 1\n\n"
    "def beta(y: int) -> int:\n"
    "    return alpha(y) * 2\n"
)

TS_SAMPLE = (
    "export function greet(name: string): string {\n"
    "  return `Hello, ${name}`;\n"
    "}\n\n"
    "export const ANSWER = 42;\n"
)

RS_SAMPLE = (
    "pub fn add(a: i32, b: i32) -> i32 { a + b }\n\n"
    "pub fn mul(a: i32, b: i32) -> i32 { a * b }\n"
)

GO_SAMPLE = (
    "package main\n\n"
    "func add(a, b int) int { return a + b }\n\n"
    "func main() { _ = add(1, 2) }\n"
)


def test_buffer_protocol_metadata_and_readonly() -> None:
    data = MD_SAMPLE.encode("utf-8")
    res = rustchunk.chunk_offsets(data, max_tokens=24, overlap=0, min_tokens=4, mode="markdown")
    assert len(res) > 1

    mv_starts = memoryview(res.starts)
    mv_ends = memoryview(res.ends)
    mv_lens = memoryview(res.token_lens)
    mv_kinds = memoryview(res.kinds)

    assert mv_starts.readonly is True
    assert mv_starts.format == "I"
    assert mv_starts.ndim == 1
    assert len(mv_starts) == len(res)

    assert mv_ends.readonly is True
    assert mv_ends.format == "I"
    assert len(mv_ends) == len(res)

    assert mv_lens.readonly is True
    assert mv_lens.format == "H"
    assert len(mv_lens) == len(res)

    assert mv_kinds.readonly is True
    assert mv_kinds.format == "B"
    assert len(mv_kinds) == len(res)

    with pytest.raises((TypeError, BufferError)):
        mv_starts[0] = 0


def test_buffer_lifetime_survives_parent_deletion() -> None:
    data = (MD_SAMPLE * 20).encode("utf-8")
    res = rustchunk.chunk_offsets(data, max_tokens=32, overlap=4, min_tokens=4, mode="markdown")
    expected_len = len(res)
    expected_first = memoryview(res.starts)[0]
    expected_last = memoryview(res.ends)[-1]

    mv_starts = memoryview(res.starts)
    mv_ends = memoryview(res.ends)
    del res
    gc.collect()

    assert len(mv_starts) == expected_len
    assert mv_starts[0] == expected_first
    assert mv_ends[-1] == expected_last


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")
def test_numpy_zero_copy_view() -> None:
    data = (MD_SAMPLE * 10).encode("utf-8")
    res = rustchunk.chunk_offsets(data, max_tokens=32, overlap=0, min_tokens=4, mode="markdown")
    starts_view = res.starts
    mv = memoryview(starts_view)
    arr = np.asarray(starts_view)

    assert arr.dtype == np.uint32
    assert arr.flags.writeable is False
    assert arr.shape == (len(res),)
    assert np.shares_memory(arr, mv)

    mv_addr = ctypes.addressof(ctypes.c_char.from_buffer_copy(mv[:1]))
    assert arr.__array_interface__["data"][0] != 0
    assert mv_addr != 0
    assert int(arr[0]) == mv[0]
    assert int(arr[-1]) == mv[-1]


@pytest.mark.parametrize(
    ("text", "mode"),
    [
        (MD_SAMPLE, "markdown"),
        (MD_SAMPLE, "text"),
        (PY_SAMPLE, "python"),
        (TS_SAMPLE, "ts"),
        (RS_SAMPLE, "rust"),
        (GO_SAMPLE, "go"),
    ],
)
def test_offsets_match_chunk_text_exact(text: str, mode: str) -> None:
    data = text.encode("utf-8")
    res = rustchunk.chunk_offsets(data, max_tokens=16, overlap=0, min_tokens=2, mode=mode)
    texts = rustchunk.chunk_text(text, max_tokens=16, overlap=0, min_tokens=2, mode=mode)
    byte_chunks = rustchunk.chunk_text_bytes(data, max_tokens=16, overlap=0, min_tokens=2, mode=mode)
    extracted = res.extract_texts(data)
    extracted_bytes = res.extract_bytes(data)

    assert len(res) == len(texts) == len(extracted) == len(byte_chunks) == len(extracted_bytes)
    starts = memoryview(res.starts)
    ends = memoryview(res.ends)
    for i in range(len(res)):
        raw_slice = data[starts[i] : ends[i]]
        assert raw_slice == byte_chunks[i] == extracted_bytes[i]
        assert raw_slice.decode("utf-8") == texts[i] == extracted[i]


@pytest.mark.parametrize("tokenizer", ["heuristic", "cl100k", "o200k"])
def test_all_tokenizers(tokenizer: str) -> None:
    data = (MD_SAMPLE * 3).encode("utf-8")
    res = rustchunk.chunk_offsets(
        data, max_tokens=32, overlap=4, min_tokens=4, mode="markdown", tokenizer=tokenizer
    )
    assert len(res) >= 1
    token_lens = memoryview(res.token_lens)
    assert all(0 < t <= 32 for t in token_lens)

    if HAS_TIKTOKEN and tokenizer in {"cl100k", "o200k"}:
        enc_name = "cl100k_base" if tokenizer == "cl100k" else "o200k_base"
        enc = tiktoken.get_encoding(enc_name)
        starts = memoryview(res.starts)
        ends = memoryview(res.ends)
        # Single atomic span check (max_tokens large enough for the whole snippet).
        whole = rustchunk.chunk_offsets(
            b"Hello, world! Testing exact BPE parity.",
            max_tokens=512,
            overlap=0,
            min_tokens=1,
            mode="text",
            tokenizer=tokenizer,
        )
        assert len(whole) == 1
        expected = len(enc.encode("Hello, world! Testing exact BPE parity."))
        assert memoryview(whole.token_lens)[0] == expected
        assert starts[0] == 0 and ends[-1] == len(data)


def test_chunk_files_small_and_large_match_chunk_offsets(tmp_path: Path) -> None:
    small_file = tmp_path / "small.md"
    small_text = MD_SAMPLE * 5
    small_file.write_text(small_text, encoding="utf-8")
    assert small_file.stat().st_size < 64 * 1024

    large_file = tmp_path / "large.md"
    large_text = MD_SAMPLE * 400
    large_file.write_text(large_text, encoding="utf-8")
    assert large_file.stat().st_size > 64 * 1024

    results = rustchunk.chunk_files(
        [str(small_file), str(large_file)],
        max_tokens=64,
        overlap=8,
        min_tokens=8,
        tokenizer="heuristic",
    )
    assert len(results) == 2

    for file_res, content in zip(results, [small_text, large_text]):
        raw = content.encode("utf-8")
        assert file_res.bytes == len(raw)
        single = rustchunk.chunk_offsets(
            raw, max_tokens=64, overlap=8, min_tokens=8, mode="markdown", tokenizer="heuristic"
        )
        assert list(memoryview(file_res.chunks.starts)) == list(memoryview(single.starts))
        assert list(memoryview(file_res.chunks.ends)) == list(memoryview(single.ends))
        assert list(memoryview(file_res.chunks.token_lens)) == list(memoryview(single.token_lens))
        assert list(memoryview(file_res.chunks.kinds)) == list(memoryview(single.kinds))


def test_error_handling() -> None:
    with pytest.raises(ValueError, match="unsupported mode"):
        rustchunk.chunk_offsets(b"hello", mode="unknown")

    with pytest.raises(ValueError, match="unsupported tokenizer"):
        rustchunk.chunk_offsets(b"hello", tokenizer="bad_tok")

    with pytest.raises(ValueError, match="max_tokens"):
        rustchunk.chunk_offsets(b"hello", max_tokens=0)

    with pytest.raises(ValueError, match="overlap"):
        rustchunk.chunk_offsets(b"hello", max_tokens=16, overlap=16)

    with pytest.raises(OSError):
        rustchunk.chunk_files(["/nonexistent/path/that/does/not/exist.md"])
