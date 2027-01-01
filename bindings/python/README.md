# rustchunk

Structure-aware, token-budgeted text, Markdown, and AST code chunker written in Rust with zero-copy Python Buffer Protocol bindings (`abi3-py311`), runtime-dispatched AVX2/NEON/SWAR token estimation, and optional cached `cl100k_base` / `o200k_base` BPE sizing.

See full benchmarks, architecture details, and documentation at https://github.com/AlirezaAbd-dev/rustchunk.

## Quickstart

```python
import numpy as np
import rustchunk

data = b"# Title\n\nFast zero-copy chunking with SIMD scanning.\n"
res = rustchunk.chunk_offsets(
    data, max_tokens=512, overlap=64, mode="markdown", tokenizer="heuristic"
)

starts = np.asarray(res.starts)          # dtype=uint32, writeable=False
ends = memoryview(res.ends)              # format="I", readonly=True
chunks = rustchunk.chunk_text(data.decode("utf-8"), tokenizer="cl100k")
```

## License

Dual-licensed under MIT OR Apache-2.0.
