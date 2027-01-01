# CLI Guide (`rustchunk`)

Fast command-line chunker for files and directories with support for heuristic SIMD sizing, exact BPE tokenization, AST splitting, and RFC 8259 JSONL output.

## Installation

### From crates.io

```bash
cargo install rustchunk-cli
```

### Prebuilt Binaries

Download standalone binaries from [GitHub Releases](https://github.com/AlirezaAbd-dev/rustchunk/releases):
- `rustchunk-x86_64-unknown-linux-gnu.tar.gz`
- `rustchunk-aarch64-unknown-linux-gnu.tar.gz`
- `rustchunk-aarch64-apple-darwin.tar.gz`
- `rustchunk-x86_64-pc-windows-msvc.zip`

---

## Usage

```text
rustchunk [OPTIONS] <PATHS>...
```

`<PATHS>...` accepts any mix of files and directories. Directories are traversed recursively in parallel across Rayon worker threads.

### Options

| Flag | Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `--mode` | `auto` \| `text` \| `markdown` \| `html` (`htm`) \| `json` (`openapi`) \| `code` | `auto` | Splitting strategy. `auto` uses AST for `.py`/`.ts`/`.tsx`/`.rs`/`.go`/`.js`/`.jsx`/`.mjs`/`.cjs`/`.java`/`.c`/`.h`/`.cpp`/`.cc`/`.cxx`/`.hpp`/`.hh`/`.hxx`/`.cs`/`.rb` (case-insensitive; `.h` maps to `C`), Markdown for `.md`/`.markdown`, HTML for `.html`/`.htm`, JSON for `.json`, and plain text otherwise. |
| `--tokenizer` | `heuristic` \| `cl100k` \| `o200k` \| `hf` | `heuristic` | Token sizing backend (`cl100k`/`o200k` require `bpe`; `hf` requires `hf-tokenizer` + `--tokenizer-file`). |
| `--tokenizer-file` | `<PATH>` | none | Path to a HuggingFace `tokenizer.json` file (auto-selects HF tokenizer if `--tokenizer` is omitted/`heuristic`; loaded once and shared across Rayon workers). |
| `--metadata` | flag | `false` | Emit `line_start`, `line_end`, 16-char hex `hash` (`xxh3`), and non-empty `symbol`, `parent_symbol`, `heading_path`, and `table_header` in JSONL output. |
| `--max-tokens` | `1..=65535` | `512` | Maximum token budget per chunk. |
| `--overlap` | `0..max_tokens` | `0` | Token overlap between consecutive chunks. |
| `--min-tokens` | `0..=65535` | `32` | Minimum trailing chunk tokens before merging into the previous chunk. |
| `--format` | `stats` \| `offsets` \| `jsonl` | `stats` | Output format. |

---

## Output Formats

### `--format stats` (default)

Prints throughput summary for benchmarking and corpus sizing:

```text
files:      5000 (errors: 0)
bytes:      20480000
chunks:     15000
elapsed_ms: 9.591
throughput: 2029.19 MB/s (1.982 GB/s)
```

### `--format offsets` (TSV)

Tab-separated fields: `path \t start \t end \t tokens \t kind`

```text
README.md	0	677	292	1
README.md	678	1493	411	0
```

### `--format jsonl` (RFC 8259)

One JSON object per chunk with RFC 8259 escaping (safe for quotes, backslashes, control bytes `0x00..=0x1F`, and UTF-8/Persian filenames):

```json
{"path":"README.md","start":0,"end":677,"tokens":292,"kind":1}
{"path":"README.md","start":678,"end":1493,"tokens":411,"kind":0}
```

With `--metadata`:

```json
{"path":"src/calc.py","start":0,"end":52,"tokens":14,"kind":3,"line_start":1,"line_end":3,"hash":"0123456789abcdef","symbol":"add","parent_symbol":"Calc"}
```

`kind` codes: `0` = `Plain`, `1` = `Heading`, `2` = `CodeBlock`, `3` = `AstSymbol`, `4` = `Table`, `5` = `HtmlBlock`, `6` = `JsonNode`.

---

## Pipeline Examples

### Inspect Chunk Distribution with `jq`

```bash
rustchunk ./src --mode auto --tokenizer cl100k --format jsonl | jq -s '
  {
    chunks: length,
    total_tokens: (map(.tokens) | add),
    avg_tokens: ((map(.tokens) | add) / length | floor)
  }
'
```

### Filter Only AST Symbols

```bash
rustchunk ./crates --mode code --format jsonl | jq -c 'select(.kind == 3)'
```

### Materialize Exact Byte Ranges in Python

```bash
rustchunk ./docs --mode markdown --format jsonl | python3 -c '
import json, sys
for line in sys.stdin:
    rec = json.loads(line)
    with open(rec["path"], "rb") as f:
        f.seek(rec["start"])
        chunk = f.read(rec["end"] - rec["start"]).decode("utf-8")
    print(f"[{rec[\"path\"]}:{rec[\"start\"]}..{rec[\"end\"]}] ({rec[\"tokens\"]} tok)")
'
```
