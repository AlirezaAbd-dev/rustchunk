from collections.abc import Buffer, Sequence
from typing import Literal

TokenizerKind = Literal["heuristic", "cl100k", "o200k", "hf"]
ChunkMode = Literal[
    "text",
    "markdown",
    "html",
    "htm",
    "json",
    "openapi",
    "python",
    "py",
    "ts",
    "typescript",
    "tsx",
    "rust",
    "rs",
    "go",
    "js",
    "javascript",
    "jsx",
    "java",
    "c",
    "cpp",
    "c++",
    "cxx",
    "cs",
    "csharp",
    "c#",
    "rb",
    "ruby",
]

class BufferView(Buffer):
    """Read-only 1D contiguous Buffer Protocol view over a ChunkIndex SoA column."""
    def __len__(self) -> int: ...

class ChunkResult:
    """Zero-copy chunk index exposing read-only Buffer Protocol views."""
    @property
    def starts(self) -> BufferView: ...
    @property
    def ends(self) -> BufferView: ...
    @property
    def token_lens(self) -> BufferView: ...
    @property
    def kinds(self) -> BufferView: ...
    @property
    def line_starts(self) -> BufferView | None: ...
    @property
    def line_ends(self) -> BufferView | None: ...
    @property
    def hashes(self) -> BufferView | None: ...
    @property
    def symbols(self) -> list[str | None] | None: ...
    @property
    def parent_symbols(self) -> list[str | None] | None: ...
    @property
    def heading_paths(self) -> list[list[str]] | None: ...
    @property
    def table_headers(self) -> list[str | None] | None: ...
    def __len__(self) -> int: ...
    def extract_texts(self, data: bytes) -> list[str]: ...
    def extract_bytes(self, data: bytes) -> list[bytes]: ...

class FileChunkResult:
    """Per-file chunking result returned by `chunk_files`."""
    @property
    def path(self) -> str: ...
    @property
    def bytes(self) -> int: ...
    @property
    def chunks(self) -> ChunkResult: ...

def chunk_offsets(
    data: bytes,
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
    mode: ChunkMode = "markdown",
    tokenizer: TokenizerKind = "heuristic",
    include_metadata: bool = False,
    tokenizer_path: str | None = None,
    tokenizer_json: str | bytes | None = None,
) -> ChunkResult:
    """Return a zero-copy `ChunkResult` exposing `starts`, `ends`, `token_lens`, and `kinds`."""
    ...

def chunk_text(
    text: str,
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
    mode: ChunkMode = "markdown",
    tokenizer: TokenizerKind = "heuristic",
    tokenizer_path: str | None = None,
    tokenizer_json: str | bytes | None = None,
) -> list[str]:
    """Drop-in API returning chunked substrings."""
    ...

def chunk_text_bytes(
    data: bytes,
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
    mode: ChunkMode = "markdown",
    tokenizer: TokenizerKind = "heuristic",
    tokenizer_path: str | None = None,
    tokenizer_json: str | bytes | None = None,
) -> list[bytes]:
    """Fast API returning chunked UTF-8 `bytes` slices without Python str decoding."""
    ...

def chunk_files(
    paths: list[str],
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
    tokenizer: TokenizerKind = "heuristic",
    include_metadata: bool = False,
    tokenizer_path: str | None = None,
    tokenizer_json: str | bytes | None = None,
) -> list[FileChunkResult]:
    """Batch-first parallel file chunking returning per-file `FileChunkResult` objects."""
    ...

class ChunkDiffResult:
    """Zero-copy incremental chunk diff exposing read-only uint32 Buffer Protocol views."""
    @property
    def added(self) -> BufferView: ...
    @property
    def removed(self) -> BufferView: ...
    @property
    def unchanged_old(self) -> BufferView: ...
    @property
    def unchanged_new(self) -> BufferView: ...

def diff_chunks(
    old_hashes: Buffer | Sequence[int],
    new_hashes: Buffer | Sequence[int],
) -> ChunkDiffResult:
    """Compute a multiset incremental diff between two sequences of uint64 chunk hashes."""
    ...
