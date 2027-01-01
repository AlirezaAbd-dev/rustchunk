use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use rayon::prelude::*;
use rustchunk_ast::{AstLanguage, AstSplitter};
use rustchunk_core::io::{load_file, ReusableBuffer, MMAP_THRESHOLD};
use rustchunk_core::parallel::chunk_files_parallel;
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{
    ChunkConfig, ChunkError, ChunkIndex, ChunkMeta, HtmlSplitter, JsonSplitter, Splitter,
    TokenSizer,
};
use rustchunk_token::FastSimdEstimator;
use walkdir::WalkDir;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Mode {
    Auto,
    Text,
    Markdown,
    #[value(alias = "htm")]
    Html,
    #[value(alias = "openapi")]
    Json,
    Code,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OutputFormat {
    Stats,
    Offsets,
    Jsonl,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Tokenizer {
    Heuristic,
    Cl100k,
    O200k,
    Hf,
}

#[derive(Parser, Debug)]
#[command(name = "rustchunk", about = "Zero-copy AST + SIMD text chunker")]
struct Args {
    /// Files or directories to process.
    #[arg(required = true)]
    paths: Vec<PathBuf>,

    /// Chunking mode.
    #[arg(long, value_enum, default_value_t = Mode::Auto)]
    mode: Mode,

    /// Maximum tokens per chunk.
    #[arg(long, default_value_t = 512)]
    max_tokens: u16,

    /// Overlap tokens between consecutive chunks.
    #[arg(long, default_value_t = 0)]
    overlap: u16,

    /// Minimum tokens before merging a trailing chunk.
    #[arg(long, default_value_t = 32)]
    min_tokens: u16,

    /// Output format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Stats)]
    format: OutputFormat,

    /// Token sizing backend.
    #[arg(long, value_enum, default_value_t = Tokenizer::Heuristic)]
    tokenizer: Tokenizer,

    /// Path to a HuggingFace `tokenizer.json` file (auto-selects HF tokenizer if `--tokenizer` is omitted/heuristic).
    #[arg(long)]
    tokenizer_file: Option<PathBuf>,

    /// Emit opt-in structural metadata (line_start, line_end, symbol, parent_symbol, heading_path).
    #[arg(long, default_value_t = false)]
    metadata: bool,
}

fn build_sizer(
    tokenizer: Tokenizer,
    tokenizer_file: Option<&Path>,
) -> io::Result<Box<dyn TokenSizer>> {
    if let Some(path) = tokenizer_file {
        if matches!(tokenizer, Tokenizer::Cl100k | Tokenizer::O200k) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--tokenizer-file cannot be combined with --tokenizer cl100k or o200k",
            ));
        }
        #[cfg(feature = "hf-tokenizer")]
        {
            return rustchunk_token::hf::load_cached_hf_tokenizer_file(path)
                .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                .map_err(|e| {
                    io::Error::other(format!(
                        "failed to load HF tokenizer {}: {e}",
                        path.display()
                    ))
                });
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let _ = path;
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "--tokenizer-file requires compiling rustchunk-cli with --features hf-tokenizer",
            ));
        }
    }

    match tokenizer {
        Tokenizer::Heuristic => Ok(Box::new(FastSimdEstimator::new())),
        Tokenizer::Hf => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--tokenizer hf requires --tokenizer-file <PATH>",
        )),
        Tokenizer::Cl100k => {
            #[cfg(feature = "bpe")]
            {
                rustchunk_token::bpe::ExactBpeSizer::cl100k()
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(|e| io::Error::other(format!("failed to load cl100k: {e}")))
            }
            #[cfg(not(feature = "bpe"))]
            {
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "cl100k tokenizer requires compiling rustchunk-cli with --features bpe",
                ))
            }
        }
        Tokenizer::O200k => {
            #[cfg(feature = "bpe")]
            {
                rustchunk_token::bpe::ExactBpeSizer::o200k()
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(|e| io::Error::other(format!("failed to load o200k: {e}")))
            }
            #[cfg(not(feature = "bpe"))]
            {
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "o200k tokenizer requires compiling rustchunk-cli with --features bpe",
                ))
            }
        }
    }
}

fn collect_files(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            for entry in WalkDir::new(p).into_iter().filter_map(Result::ok) {
                if entry.file_type().is_file() {
                    files.push(entry.into_path());
                }
            }
        }
    }
    files
}

fn make_splitter(path: &Path, mode: Mode, config: ChunkConfig) -> Box<dyn Splitter> {
    match mode {
        Mode::Text => Box::new(TextSplitter::new(false, config)),
        Mode::Markdown => Box::new(TextSplitter::new(true, config)),
        Mode::Html => Box::new(HtmlSplitter::new(config)),
        Mode::Json => Box::new(JsonSplitter::new(config)),
        Mode::Code => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return Box::new(AstSplitter::new(lang, config));
                }
            }
            Box::new(TextSplitter::new(false, config))
        }
        Mode::Auto => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return Box::new(AstSplitter::new(lang, config));
                }
                if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
                    return Box::new(TextSplitter::new(true, config));
                }
                if ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm") {
                    return Box::new(HtmlSplitter::new(config));
                }
                if ext.eq_ignore_ascii_case("json") {
                    return Box::new(JsonSplitter::new(config));
                }
            }
            Box::new(TextSplitter::new(false, config))
        }
    }
}

fn split_file_with_metadata(
    path: &Path,
    mode: Mode,
    bytes: &[u8],
    config: ChunkConfig,
    sizer: &dyn TokenSizer,
) -> Result<(ChunkIndex, ChunkMeta), ChunkError> {
    match mode {
        Mode::Text => TextSplitter::new(false, config).split_with_metadata(bytes, sizer),
        Mode::Markdown => TextSplitter::new(true, config).split_with_metadata(bytes, sizer),
        Mode::Html => HtmlSplitter::new(config).split_with_metadata(bytes, sizer),
        Mode::Json => JsonSplitter::new(config).split_with_metadata(bytes, sizer),
        Mode::Code => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return AstSplitter::new(lang, config)
                        .split_with_metadata(bytes, &config, sizer);
                }
            }
            TextSplitter::new(false, config).split_with_metadata(bytes, sizer)
        }
        Mode::Auto => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return AstSplitter::new(lang, config)
                        .split_with_metadata(bytes, &config, sizer);
                }
                if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
                    return TextSplitter::new(true, config).split_with_metadata(bytes, sizer);
                }
                if ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm") {
                    return HtmlSplitter::new(config).split_with_metadata(bytes, sizer);
                }
                if ext.eq_ignore_ascii_case("json") {
                    return JsonSplitter::new(config).split_with_metadata(bytes, sizer);
                }
            }
            TextSplitter::new(false, config).split_with_metadata(bytes, sizer)
        }
    }
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    let config = ChunkConfig {
        max_tokens: args.max_tokens,
        overlap_tokens: args.overlap,
        min_chunk_tokens: args.min_tokens,
    };

    let files = collect_files(&args.paths);
    let keep_indices = !matches!(args.format, OutputFormat::Stats);
    let sizer = build_sizer(args.tokenizer, args.tokenizer_file.as_deref())?;

    let t0 = Instant::now();
    type CliFileEntry = (PathBuf, usize, usize, Option<ChunkIndex>, Option<ChunkMeta>);
    let results: Vec<Result<CliFileEntry, ChunkError>> = if args.metadata {
        files
            .par_iter()
            .map_init(
                || ReusableBuffer::with_capacity(MMAP_THRESHOLD as usize),
                |buf, path| {
                    let view = load_file(path, buf)?;
                    let bytes = view.len();
                    let (idx, meta) =
                        split_file_with_metadata(path, args.mode, &view, config, sizer.as_ref())?;
                    let chunks = idx.len();
                    Ok((
                        path.clone(),
                        bytes,
                        chunks,
                        if keep_indices { Some(idx) } else { None },
                        if keep_indices { Some(meta) } else { None },
                    ))
                },
            )
            .collect()
    } else {
        chunk_files_parallel(&files, sizer.as_ref(), &config, keep_indices, |path| {
            make_splitter(path, args.mode, config)
        })
        .into_iter()
        .map(|r| r.map(|info| (info.path, info.bytes, info.chunks, info.index, None)))
        .collect()
    };
    let elapsed = t0.elapsed();

    let mut total_bytes: u64 = 0;
    let mut total_chunks: u64 = 0;
    let mut ok_files: u64 = 0;
    let mut err_files: u64 = 0;

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for res in results {
        match res {
            Ok((path, bytes, chunks, index, meta)) => {
                ok_files += 1;
                total_bytes += bytes as u64;
                total_chunks += chunks as u64;

                if let Some(idx) = index {
                    match args.format {
                        OutputFormat::Stats => {}
                        OutputFormat::Offsets => {
                            for i in 0..idx.len() {
                                writeln!(
                                    out,
                                    "{}\t{}\t{}\t{}\t{}",
                                    path.display(),
                                    idx.starts[i],
                                    idx.ends[i],
                                    idx.token_lens[i],
                                    idx.kinds[i]
                                )?;
                            }
                        }
                        OutputFormat::Jsonl => {
                            let path_str = path.to_string_lossy();
                            for i in 0..idx.len() {
                                out.write_all(b"{\"path\":")?;
                                write_json_escaped(&mut out, &path_str)?;
                                write!(
                                    out,
                                    ",\"start\":{},\"end\":{},\"tokens\":{},\"kind\":{}",
                                    idx.starts[i], idx.ends[i], idx.token_lens[i], idx.kinds[i]
                                )?;
                                if let Some(ref m) = meta {
                                    write!(
                                        out,
                                        ",\"line_start\":{},\"line_end\":{}",
                                        m.line_starts[i], m.line_ends[i]
                                    )?;
                                    if let Some(h) = m.hash(i) {
                                        write!(out, ",\"hash\":\"{:016x}\"", h)?;
                                    }
                                    if let Some(sym) = m.symbol(i) {
                                        out.write_all(b",\"symbol\":")?;
                                        write_json_escaped(&mut out, sym)?;
                                    }
                                    if let Some(parent) = m.parent_symbol(i) {
                                        out.write_all(b",\"parent_symbol\":")?;
                                        write_json_escaped(&mut out, parent)?;
                                    }
                                    let hp = m.heading_path(i);
                                    if !hp.is_empty() {
                                        out.write_all(b",\"heading_path\":[")?;
                                        for (hi, h) in hp.iter().enumerate() {
                                            if hi > 0 {
                                                out.write_all(b",")?;
                                            }
                                            write_json_escaped(&mut out, h)?;
                                        }
                                        out.write_all(b"]")?;
                                    }
                                    if let Some(th) = m.table_header(i) {
                                        out.write_all(b",\"table_header\":")?;
                                        write_json_escaped(&mut out, th)?;
                                    }
                                }
                                writeln!(out, "}}")?;
                            }
                        }
                    }
                }
            }
            Err(e) => {
                err_files += 1;
                eprintln!("warning: {}", e);
            }
        }
    }

    if matches!(args.format, OutputFormat::Stats) {
        let secs = elapsed.as_secs_f64().max(1e-9);
        let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / secs;
        let gb_s = (total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / secs;
        writeln!(out, "files:      {} (errors: {})", ok_files, err_files)?;
        writeln!(out, "bytes:      {}", total_bytes)?;
        writeln!(out, "chunks:     {}", total_chunks)?;
        writeln!(out, "elapsed_ms: {:.3}", secs * 1000.0)?;
        writeln!(out, "throughput: {:.2} MB/s ({:.3} GB/s)", mb_s, gb_s)?;
    }

    out.flush()
}

/// Writes `s` as an RFC 8259 JSON string literal (including surrounding quotes).
fn write_json_escaped(out: &mut impl Write, s: &str) -> io::Result<()> {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    out.write_all(b"\"")?;
    let bytes = s.as_bytes();
    let mut start = 0;

    for (i, &b) in bytes.iter().enumerate() {
        let esc: &[u8] = match b {
            b'"' => b"\\\"",
            b'\\' => b"\\\\",
            0x08 => b"\\b",
            0x0C => b"\\f",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            0x00..=0x1F => {
                if start < i {
                    out.write_all(&bytes[start..i])?;
                }
                let buf = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0F) as usize],
                ];
                out.write_all(&buf)?;
                start = i + 1;
                continue;
            }
            _ => continue,
        };

        if start < i {
            out.write_all(&bytes[start..i])?;
        }
        out.write_all(esc)?;
        start = i + 1;
    }

    if start < bytes.len() {
        out.write_all(&bytes[start..])?;
    }
    out.write_all(b"\"")
}

#[cfg(test)]
mod tests {
    use super::write_json_escaped;

    fn escape(s: &str) -> String {
        let mut buf = Vec::new();
        write_json_escaped(&mut buf, s).expect("writing to Vec cannot fail");
        String::from_utf8(buf).expect("output must be valid UTF-8")
    }

    #[test]
    fn escapes_empty_and_plain_ascii() {
        assert_eq!(escape(""), r#""""#);
        assert_eq!(escape("dir/file_name.txt"), r#""dir/file_name.txt""#);
    }

    #[test]
    fn escapes_quotes_and_backslashes() {
        assert_eq!(escape(r#"a"b\c"#), r#""a\"b\\c""#);
    }

    #[test]
    fn escapes_whitespace_and_control_bytes() {
        assert_eq!(
            escape("a\tb\nc\rd\x08e\x0cf\x00g\x1fh"),
            r#""a\tb\nc\rd\be\ff\u0000g\u001fh""#
        );
        for b in 0x00u8..=0x1F {
            let s = (b as char).to_string();
            let expected = match b {
                0x08 => r#""\b""#.to_string(),
                0x0C => r#""\f""#.to_string(),
                b'\n' => r#""\n""#.to_string(),
                b'\r' => r#""\r""#.to_string(),
                b'\t' => r#""\t""#.to_string(),
                _ => format!(r#""\u{:04x}""#, b),
            };
            assert_eq!(escape(&s), expected, "byte 0x{b:02x}");
        }
    }

    #[test]
    fn preserves_utf8_verbatim() {
        let persian = "گزارش/فایل_تست.md";
        assert_eq!(escape(persian), format!("\"{persian}\""));
        let emoji = "notes/🚀_data.txt";
        assert_eq!(escape(emoji), format!("\"{emoji}\""));
    }
}
