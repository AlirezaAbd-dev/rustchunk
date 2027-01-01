def chunk_offsets(
    data: bytes,
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
    mode: str = "markdown",
) -> tuple[bytes, bytes]:
    """Return packed little-endian uint32 (starts, ends) byte buffers without allocating Python strings."""
    ...

def chunk_text(
    text: str,
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
    mode: str = "markdown",
) -> list[str]:
    """Drop-in API returning chunked substrings."""
    ...

def chunk_files(
    paths: list[str],
    max_tokens: int = 512,
    overlap: int = 0,
    min_tokens: int = 32,
) -> list[tuple[int, int]]:
    """Batch-first parallel file chunking returning (bytes, chunks) per file with GIL released."""
    ...
