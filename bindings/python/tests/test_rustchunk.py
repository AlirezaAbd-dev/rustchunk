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

JS_SAMPLE = (
    "export function add(a, b) { return a + b; }\n\n"
    "export const Card = () => <div>Hi</div>;\n"
)

JAVA_SAMPLE = (
    "public class Alpha { public int x() { return 1; } }\n\n"
    "public class Beta { public int y() { return 2; } }\n"
)

C_SAMPLE = (
    "int add(int a, int b) { return a + b; }\n\n"
    "int sub(int a, int b) { return a - b; }\n"
)

CPP_SAMPLE = (
    "namespace math { int add(int a, int b) { return a + b; } }\n\n"
    "class Box { public: int v = 0; };\n"
)

CSHARP_SAMPLE = (
    "public class Foo { public int X() => 1; }\n\n"
    "public class Bar { public int Y() => 2; }\n"
)

RUBY_SAMPLE = (
    "def alpha\n  1\nend\n\n"
    "def beta\n  2\nend\n"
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
        (JS_SAMPLE, "javascript"),
        (JAVA_SAMPLE, "java"),
        (C_SAMPLE, "c"),
        (CPP_SAMPLE, "cpp"),
        (CSHARP_SAMPLE, "csharp"),
        (RUBY_SAMPLE, "ruby"),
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
    small_file.write_bytes(small_text.encode("utf-8"))
    assert small_file.stat().st_size < 64 * 1024

    large_file = tmp_path / "large.md"
    large_text = MD_SAMPLE * 400
    large_file.write_bytes(large_text.encode("utf-8"))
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


@pytest.mark.parametrize(
    ("ext", "sample"),
    [
        ("js", JS_SAMPLE),
        ("java", JAVA_SAMPLE),
        ("c", C_SAMPLE),
        ("cpp", CPP_SAMPLE),
        ("cs", CSHARP_SAMPLE),
        ("rb", RUBY_SAMPLE),
    ],
)
def test_chunk_files_new_ast_languages(tmp_path: Path, ext: str, sample: str) -> None:
    p = tmp_path / f"sample.{ext}"
    p.write_text(sample, encoding="utf-8")
    res = rustchunk.chunk_files([str(p)], max_tokens=16, overlap=0, min_tokens=1)
    assert len(res) == 1
    kinds = list(memoryview(res[0].chunks.kinds))
    assert kinds and all(k == 3 for k in kinds)


def test_oversized_multilingual_sentence_boundaries() -> None:
    en = "First sentence ends cleanly. Second sentence has 3.14159 inside! Third sentence ends? Fourth sentence finishes."
    chunks_en = rustchunk.chunk_text(en, max_tokens=16, overlap=0, min_tokens=0, mode="text")
    assert len(chunks_en) >= 2
    assert chunks_en[0].endswith((". ", "! ", "? "))

    fa = "این اولین جمله فارسی است؟ جمله دوم ادامه دارد» جمله سوم برای تست است. پایان متن."
    chunks_fa = rustchunk.chunk_text(fa, max_tokens=20, overlap=0, min_tokens=0, mode="text")
    assert len(chunks_fa) >= 2
    assert chunks_fa[0].endswith(("؟ ", "» ", ". "))

    cjk = "これは最初の文です。次の文は続きます！質問もあります？最後の文です。"
    chunks_cjk = rustchunk.chunk_text(cjk, max_tokens=16, overlap=0, min_tokens=0, mode="text")
    assert len(chunks_cjk) >= 2
    assert chunks_cjk[0].endswith(("。", "！", "？"))


def test_structural_metadata_opt_in(tmp_path: Path) -> None:
    md = b"# Top\n\n## Sub\n\nParagraph text here.\n"
    no_meta = rustchunk.chunk_offsets(md, max_tokens=8, min_tokens=0, mode="markdown")
    assert no_meta.line_starts is None
    assert no_meta.line_ends is None
    assert no_meta.symbols is None
    assert no_meta.parent_symbols is None
    assert no_meta.heading_paths is None

    with_meta = rustchunk.chunk_offsets(
        md, max_tokens=8, min_tokens=0, mode="markdown", include_metadata=True
    )
    mv_ls = memoryview(with_meta.line_starts)
    mv_le = memoryview(with_meta.line_ends)
    assert mv_ls.readonly is True and mv_ls.format == "I"
    assert len(mv_ls) == len(with_meta)
    assert len(mv_le) == len(with_meta)
    assert all(1 <= ls <= le for ls, le in zip(mv_ls, mv_le))
    if HAS_NUMPY:
        arr = np.asarray(with_meta.line_ends)
        assert arr.dtype == np.uint32 and arr.flags.writeable is False
    assert ["Top", "Sub"] in with_meta.heading_paths

    py_file = tmp_path / "calc.py"
    py_file.write_text("class Calc:\n    def add(self, x, y):\n        return x + y\n", encoding="utf-8")
    files_meta = rustchunk.chunk_files([str(py_file)], include_metadata=True)
    assert len(files_meta) == 1
    chunks = files_meta[0].chunks
    assert chunks.symbols == ["add"]
    assert chunks.parent_symbols == ["Calc"]
    assert list(memoryview(chunks.line_starts)) == [1]
    assert list(memoryview(chunks.line_ends)) == [3]


def test_chunk_hashes_and_diff_chunks() -> None:
    no_meta = rustchunk.chunk_offsets(b"hello world\n", mode="text")
    assert no_meta.hashes is None

    old_src = b"def alpha():\n    return 1\n\ndef beta():\n    return 2\n"
    new_src = b"# prepended comment\ndef alpha():\n    return 1\n\ndef beta():\n    return 2\n\ndef gamma():\n    return 3\n"
    old_res = rustchunk.chunk_offsets(
        old_src, max_tokens=10, min_tokens=0, mode="python", include_metadata=True
    )
    new_res = rustchunk.chunk_offsets(
        new_src, max_tokens=10, min_tokens=0, mode="python", include_metadata=True
    )

    mv_old = memoryview(old_res.hashes)
    mv_new = memoryview(new_res.hashes)
    assert mv_old.readonly is True and mv_old.format == "Q"
    assert len(mv_old) == len(old_res)
    if HAS_NUMPY:
        arr = np.asarray(old_res.hashes)
        assert arr.dtype == np.uint64 and arr.flags.writeable is False

    # Line-shift stability: alpha and beta hashes remain unchanged after prepending a comment.
    diff_buf = rustchunk.diff_chunks(old_res.hashes, new_res.hashes)
    diff_list = rustchunk.diff_chunks(list(mv_old), list(mv_new))
    assert list(memoryview(diff_buf.unchanged_old)) == list(memoryview(diff_list.unchanged_old))
    assert list(memoryview(diff_buf.added)) == list(memoryview(diff_list.added))
    assert list(memoryview(diff_buf.removed)) == list(memoryview(diff_list.removed))
    assert len(memoryview(diff_buf.unchanged_old)) == 2
    assert len(memoryview(diff_buf.added)) >= 1
    assert len(memoryview(diff_buf.removed)) == 0


def test_markdown_table_headers_html_and_json_modes(tmp_path: Path) -> None:
    table_md = (
        "| Key | Value |\n"
        "| --- | ----- |\n"
        "| alpha | 1000 |\n"
        "| beta  | 2000 |\n"
        "| gamma | 3000 |\n"
        "| delta | 4000 |\n"
    )
    t_res = rustchunk.chunk_offsets(
        table_md.encode("utf-8"), max_tokens=18, min_tokens=0, mode="markdown", include_metadata=True
    )
    assert t_res.table_headers is not None
    assert t_res.table_headers[0] is None
    assert t_res.table_headers[1] == "| Key | Value |\n| --- | ----- |\n"
    t_texts = rustchunk.chunk_text(table_md, max_tokens=18, min_tokens=0, mode="markdown")
    assert len(t_texts) >= 2
    assert t_texts[1].startswith("| Key | Value |\n| --- | ----- |\n")

    html = b"<html><head><script>secret()</script></head><body><h1>Docs</h1><p>Hello HTML.</p></body></html>"
    h_res = rustchunk.chunk_offsets(html, max_tokens=8, min_tokens=0, mode="html", include_metadata=True)
    assert all(k == 5 for k in memoryview(h_res.kinds))
    assert all("secret" not in s for s in h_res.extract_texts(html))
    assert ["Docs"] in h_res.heading_paths

    openapi = b'{"openapi":"3.1.0","paths":{"/v1/items":{"get":{"summary":"List items with pagination and filtering support"},"post":{"summary":"Create an item in the store with full validation"}}}}'
    j_res = rustchunk.chunk_offsets(openapi, max_tokens=32, min_tokens=0, mode="openapi", include_metadata=True)
    assert all(k == 6 for k in memoryview(j_res.kinds))
    assert "post" in j_res.symbols
    assert "/v1/items" in j_res.parent_symbols

    html_file = tmp_path / "page.html"
    json_file = tmp_path / "api.json"
    html_file.write_bytes(html)
    json_file.write_bytes(openapi)
    files = rustchunk.chunk_files([str(html_file), str(json_file)], max_tokens=18, min_tokens=0, include_metadata=True)
    assert all(k == 5 for k in memoryview(files[0].chunks.kinds))
    assert all(k == 6 for k in memoryview(files[1].chunks.kinds))


_HF_WORDPIECE_JSON = """{
  "version": "1.0",
  "truncation": { "max_length": 8, "strategy": "LongestFirst", "stride": 0, "direction": "Right" },
  "padding": { "strategy": { "Fixed": 16 }, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]" },
  "added_tokens": [
    { "id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    { "id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
  ],
  "normalizer": { "type": "Lowercase" },
  "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": { "[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "rust": 4, "chunk": 5, "fast": 6 }
  }
}"""


def test_hf_tokenizer_path_json_stripping_and_validation(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(_HF_WORDPIECE_JSON, encoding="utf-8")
    doc = ("hello world rust chunk fast " * 25).encode("utf-8")  # 125 tokens

    res_path = rustchunk.chunk_offsets(
        doc, max_tokens=20, min_tokens=0, mode="text", tokenizer_path=str(tok_path)
    )
    res_str = rustchunk.chunk_offsets(
        doc, max_tokens=20, min_tokens=0, mode="text", tokenizer_json=_HF_WORDPIECE_JSON
    )
    res_bytes = rustchunk.chunk_offsets(
        doc, max_tokens=20, min_tokens=0, mode="text", tokenizer_json=_HF_WORDPIECE_JSON.encode("utf-8")
    )
    assert list(memoryview(res_path.token_lens)) == list(memoryview(res_str.token_lens))
    assert list(memoryview(res_path.token_lens)) == list(memoryview(res_bytes.token_lens))
    assert sum(memoryview(res_path.token_lens)) == 125
    assert len(res_path) >= 7

    # Repeated call hits cache and matches chunk_text / chunk_files.
    chunks = rustchunk.chunk_text(
        doc.decode("utf-8"), max_tokens=20, min_tokens=0, mode="text", tokenizer="hf", tokenizer_path=str(tok_path)
    )
    assert len(chunks) == len(res_path)
    doc_file = tmp_path / "doc.txt"
    doc_file.write_bytes(doc)
    files = rustchunk.chunk_files([str(doc_file)], max_tokens=20, min_tokens=0, tokenizer_path=str(tok_path))
    assert sum(memoryview(files[0].chunks.token_lens)) == 125

    # Validation errors.
    with pytest.raises(ValueError):
        rustchunk.chunk_offsets(doc, tokenizer="hf")
    with pytest.raises(ValueError):
        rustchunk.chunk_offsets(doc, tokenizer_path=str(tok_path), tokenizer_json=_HF_WORDPIECE_JSON)
    with pytest.raises(ValueError):
        rustchunk.chunk_offsets(doc, tokenizer="cl100k", tokenizer_json=_HF_WORDPIECE_JSON)
    with pytest.raises(ValueError):
        rustchunk.chunk_offsets(doc, tokenizer_json="{invalid")
    with pytest.raises(ValueError):
        rustchunk.chunk_offsets(doc, tokenizer_path=str(tmp_path / "missing.json"))

