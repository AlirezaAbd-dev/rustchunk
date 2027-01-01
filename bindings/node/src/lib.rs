use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use rayon::prelude::*;
use rustchunk_ast::{AstLanguage, AstSplitter};
use rustchunk_core::io::{load_file, IoError, ReusableBuffer};
use rustchunk_core::merge::merge_spans;
use rustchunk_core::parallel::{chunk_files_parallel, chunk_large_slice_parallel};
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{chunk_bytes, ChunkConfig, ChunkError, ChunkIndex, Splitter, TokenSizer};
use rustchunk_token::FastSimdEstimator;

/// Options controlling token budget, overlap, splitting mode, and tokenizer backend.
#[napi(object)]
#[derive(Clone, Debug, Default)]
pub struct ChunkOptions {
    pub max_tokens: Option<u32>,
    pub overlap: Option<u32>,
    pub min_tokens: Option<u32>,
    pub mode: Option<String>,
    pub tokenizer: Option<String>,
}

/// Zero-copy chunk index exposing TypedArray columns backed directly by Rust `Vec` allocations.
#[napi(object)]
pub struct ChunkResult {
    pub starts: Uint32Array,
    pub ends: Uint32Array,
    pub token_lens: Uint16Array,
    pub kinds: Uint8Array,
}

impl ChunkResult {
    fn from_index(index: ChunkIndex) -> Self {
        Self {
            starts: Uint32Array::new(index.starts),
            ends: Uint32Array::new(index.ends),
            token_lens: Uint16Array::new(index.token_lens),
            kinds: Uint8Array::new(index.kinds),
        }
    }
}

/// Per-file chunking result returned by `chunkFiles`.
#[napi(object)]
pub struct FileChunkResult {
    pub path: String,
    pub bytes: u32,
    pub chunks: ChunkResult,
}

/// Single-pass per-file chunking result returned by `chunkFilesText`.
///
/// Includes both zero-copy TypedArray offsets/metadata and UTF-8 chunk strings
/// sliced from the same file buffer to avoid double disk I/O.
#[napi(object)]
pub struct FileTextChunkResult {
    pub path: String,
    pub chunks: Vec<String>,
    pub starts: Uint32Array,
    pub ends: Uint32Array,
    pub token_lens: Uint16Array,
    pub kinds: Uint8Array,
    pub length: u32,
}

fn validate_config(options: Option<&ChunkOptions>) -> Result<ChunkConfig> {
    let max_tokens_u32 = options.and_then(|o| o.max_tokens).unwrap_or(512);
    let overlap_u32 = options.and_then(|o| o.overlap).unwrap_or(0);
    let min_tokens_u32 = options.and_then(|o| o.min_tokens).unwrap_or(32);

    if max_tokens_u32 == 0 || max_tokens_u32 > u16::MAX as u32 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("maxTokens must be between 1 and {}", u16::MAX),
        ));
    }
    if overlap_u32 >= max_tokens_u32 {
        return Err(Error::new(
            Status::InvalidArg,
            "overlap must be strictly less than maxTokens",
        ));
    }
    if min_tokens_u32 > u16::MAX as u32 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("minTokens must be between 0 and {}", u16::MAX),
        ));
    }

    Ok(ChunkConfig {
        max_tokens: max_tokens_u32 as u16,
        overlap_tokens: overlap_u32 as u16,
        min_chunk_tokens: min_tokens_u32 as u16,
    })
}

fn resolve_mode(options: Option<&ChunkOptions>, default_mode: &str) -> Result<String> {
    let mode = options
        .and_then(|o| o.mode.as_deref())
        .unwrap_or(default_mode)
        .to_ascii_lowercase();
    match mode.as_str() {
        "auto" | "text" | "markdown" | "code" => Ok(mode),
        other if AstLanguage::from_name(other).is_some() => Ok(mode),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unsupported mode: {other}"),
        )),
    }
}

fn resolve_tokenizer(options: Option<&ChunkOptions>) -> Result<String> {
    let tok = options
        .and_then(|o| o.tokenizer.as_deref())
        .unwrap_or("heuristic")
        .to_ascii_lowercase();
    match tok.as_str() {
        "heuristic" | "cl100k" | "o200k" => Ok(tok),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unsupported tokenizer: {other} (expected 'heuristic', 'cl100k', or 'o200k')"),
        )),
    }
}

fn build_sizer(tokenizer: &str) -> Result<Box<dyn TokenSizer>> {
    match tokenizer {
        "heuristic" => Ok(Box::new(FastSimdEstimator::new())),
        "cl100k" => {
            #[cfg(feature = "bpe")]
            {
                rustchunk_token::bpe::ExactBpeSizer::cl100k()
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(|e| Error::new(Status::GenericFailure, e))
            }
            #[cfg(not(feature = "bpe"))]
            {
                Err(Error::new(
                    Status::InvalidArg,
                    "tokenizer 'cl100k' requires building rustchunk-node with the 'bpe' feature",
                ))
            }
        }
        "o200k" => {
            #[cfg(feature = "bpe")]
            {
                rustchunk_token::bpe::ExactBpeSizer::o200k()
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(|e| Error::new(Status::GenericFailure, e))
            }
            #[cfg(not(feature = "bpe"))]
            {
                Err(Error::new(
                    Status::InvalidArg,
                    "tokenizer 'o200k' requires building rustchunk-node with the 'bpe' feature",
                ))
            }
        }
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unsupported tokenizer: {other}"),
        )),
    }
}

fn map_chunk_error(err: ChunkError) -> Error {
    match err {
        ChunkError::Io(IoError::Io(io_err)) => {
            Error::new(Status::GenericFailure, io_err.to_string())
        }
        ChunkError::InputTooLarge { .. } => Error::new(Status::InvalidArg, err.to_string()),
    }
}

fn run_chunk(
    bytes: &[u8],
    config: ChunkConfig,
    mode: &str,
    sizer: &dyn TokenSizer,
) -> Result<ChunkIndex> {
    rustchunk_core::validate_input_len(bytes.len()).map_err(map_chunk_error)?;
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();

    match mode {
        "text" | "code" => {
            let sp = TextSplitter::new(false, config);
            chunk_large_slice_parallel(bytes, &sp, sizer, &config, &mut merged)
                .map_err(map_chunk_error)?;
        }
        "markdown" | "auto" => {
            let sp = TextSplitter::new(true, config);
            chunk_large_slice_parallel(bytes, &sp, sizer, &config, &mut merged)
                .map_err(map_chunk_error)?;
        }
        other => {
            if let Some(lang) = AstLanguage::from_name(other) {
                AstSplitter::new(lang, config).split_into(bytes, sizer, &mut raw);
                merge_spans(&raw, &config, &mut merged);
            } else {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unsupported mode: {other}"),
                ));
            }
        }
    }

    Ok(merged)
}

fn make_file_splitter(path: &Path, mode: &str, config: ChunkConfig) -> Box<dyn Splitter> {
    match mode {
        "text" => Box::new(TextSplitter::new(false, config)),
        "markdown" => Box::new(TextSplitter::new(true, config)),
        "code" => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return Box::new(AstSplitter::new(lang, config));
                }
            }
            Box::new(TextSplitter::new(false, config))
        }
        "auto" => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return Box::new(AstSplitter::new(lang, config));
                }
                if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
                    return Box::new(TextSplitter::new(true, config));
                }
            }
            Box::new(TextSplitter::new(false, config))
        }
        other => {
            if let Some(lang) = AstLanguage::from_name(other) {
                Box::new(AstSplitter::new(lang, config))
            } else {
                Box::new(TextSplitter::new(false, config))
            }
        }
    }
}

fn input_as_bytes<'a>(
    input: &'a Either3<String, BufferSlice<'a>, Uint8ArraySlice<'a>>,
) -> &'a [u8] {
    match input {
        Either3::A(s) => s.as_bytes(),
        Either3::B(buf) => buf.as_ref(),
        Either3::C(arr) => arr.as_ref(),
    }
}

/// Synchronous zero-copy offset chunking.
///
/// Borrows `Buffer`/`Uint8Array` input bytes directly without copying and returns
/// TypedArray columns backed by Rust allocations.
#[napi]
pub fn chunk_offsets_sync(
    input: Either3<String, BufferSlice<'_>, Uint8ArraySlice<'_>>,
    options: Option<ChunkOptions>,
) -> Result<ChunkResult> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "markdown")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let sizer = build_sizer(&tokenizer)?;
    let bytes = input_as_bytes(&input);
    let idx = run_chunk(bytes, config, &mode, sizer.as_ref())?;
    Ok(ChunkResult::from_index(idx))
}

/// Synchronous chunking returning UTF-8 string slices.
#[napi]
pub fn chunk_text_sync(
    input: Either3<String, BufferSlice<'_>, Uint8ArraySlice<'_>>,
    options: Option<ChunkOptions>,
) -> Result<Vec<String>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "markdown")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let sizer = build_sizer(&tokenizer)?;
    let bytes = input_as_bytes(&input);
    let idx = run_chunk(bytes, config, &mode, sizer.as_ref())?;

    let mut out = Vec::with_capacity(idx.len());
    for i in 0..idx.len() {
        let s = idx.starts[i] as usize;
        let e = idx.ends[i] as usize;
        let slice = bytes.get(s..e).ok_or_else(|| {
            Error::new(
                Status::GenericFailure,
                format!("chunk offset out of bounds: {s}..{e} (len={})", bytes.len()),
            )
        })?;
        let text = std::str::from_utf8(slice).map_err(|err| {
            Error::new(
                Status::InvalidArg,
                format!("chunk {i} is not valid UTF-8: {err}"),
            )
        })?;
        out.push(text.to_owned());
    }
    Ok(out)
}

pub struct ChunkOffsetsTask {
    bytes: Vec<u8>,
    config: ChunkConfig,
    mode: String,
    tokenizer: String,
}

impl Task for ChunkOffsetsTask {
    type Output = ChunkIndex;
    type JsValue = ChunkResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let sizer = build_sizer(&self.tokenizer)?;
        run_chunk(&self.bytes, self.config, &self.mode, sizer.as_ref())
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(ChunkResult::from_index(output))
    }
}

/// Asynchronous offset chunking executing on the libuv worker pool.
///
/// Copies input bytes on the JS thread before dispatching to the worker thread so
/// shared JS `Buffer`/`Uint8Array` memory is never read off-thread.
#[napi(ts_return_type = "Promise<ChunkResult>")]
pub fn chunk_offsets(
    input: Either3<String, BufferSlice<'_>, Uint8ArraySlice<'_>>,
    options: Option<ChunkOptions>,
) -> Result<AsyncTask<ChunkOffsetsTask>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "markdown")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    // Copy onto an owned Vec on the JS thread before executing off-thread.
    let bytes = input_as_bytes(&input).to_vec();

    Ok(AsyncTask::new(ChunkOffsetsTask {
        bytes,
        config,
        mode,
        tokenizer,
    }))
}

pub struct ChunkFilesTask {
    paths: Vec<PathBuf>,
    config: ChunkConfig,
    mode: String,
    tokenizer: String,
}

impl Task for ChunkFilesTask {
    type Output = Vec<(String, u32, ChunkIndex)>;
    type JsValue = Vec<FileChunkResult>;

    fn compute(&mut self) -> Result<Self::Output> {
        let sizer = build_sizer(&self.tokenizer)?;
        let config = self.config;
        let mode = &self.mode;
        let results = chunk_files_parallel(&self.paths, sizer.as_ref(), &config, true, |path| {
            make_file_splitter(path, mode, config)
        });

        let mut out = Vec::with_capacity(results.len());
        for res in results {
            let info = res.map_err(map_chunk_error)?;
            let bytes = u32::try_from(info.bytes).map_err(|_| {
                Error::new(
                    Status::InvalidArg,
                    format!("file exceeds u32::MAX bytes: {}", info.path.display()),
                )
            })?;
            out.push((
                info.path.to_string_lossy().into_owned(),
                bytes,
                info.index.unwrap_or_default(),
            ));
        }
        Ok(out)
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output
            .into_iter()
            .map(|(path, bytes, idx)| FileChunkResult {
                path,
                bytes,
                chunks: ChunkResult::from_index(idx),
            })
            .collect())
    }
}

/// Asynchronous batch-parallel file chunking using rustchunk's hybrid I/O + Rayon pipeline.
#[napi(ts_return_type = "Promise<Array<FileChunkResult>>")]
pub fn chunk_files(
    paths: Vec<String>,
    options: Option<ChunkOptions>,
) -> Result<AsyncTask<ChunkFilesTask>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "auto")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let path_bufs = paths.into_iter().map(PathBuf::from).collect();

    Ok(AsyncTask::new(ChunkFilesTask {
        paths: path_bufs,
        config,
        mode,
        tokenizer,
    }))
}

pub struct ChunkFilesTextTask {
    paths: Vec<PathBuf>,
    config: ChunkConfig,
    mode: String,
    tokenizer: String,
}

impl Task for ChunkFilesTextTask {
    type Output = Vec<(String, Vec<String>, ChunkIndex)>;
    type JsValue = Vec<FileTextChunkResult>;

    fn compute(&mut self) -> Result<Self::Output> {
        let sizer = build_sizer(&self.tokenizer)?;
        let config = self.config;
        let mode = &self.mode;

        let results: Vec<Result<(String, Vec<String>, ChunkIndex)>> = self
            .paths
            .par_iter()
            .map_init(
                || (ReusableBuffer::with_capacity(64 * 1024), ChunkIndex::new()),
                |(buf, idx), path| {
                    let view =
                        load_file(path, buf).map_err(|e| map_chunk_error(ChunkError::Io(e)))?;
                    let bytes: &[u8] = &view;
                    let splitter = make_file_splitter(path, mode, config);
                    chunk_bytes(bytes, splitter.as_ref(), sizer.as_ref(), &config, idx)
                        .map_err(map_chunk_error)?;

                    let mut chunks = Vec::with_capacity(idx.len());
                    for i in 0..idx.len() {
                        let s = idx.starts[i] as usize;
                        let e = idx.ends[i] as usize;
                        let slice = bytes.get(s..e).ok_or_else(|| {
                            Error::new(
                                Status::GenericFailure,
                                format!(
                                    "chunk offset out of bounds in {}: {s}..{e} (len={})",
                                    path.display(),
                                    bytes.len()
                                ),
                            )
                        })?;
                        let text = std::str::from_utf8(slice).map_err(|err| {
                            Error::new(
                                Status::InvalidArg,
                                format!(
                                    "chunk {i} in {} is not valid UTF-8: {err}",
                                    path.display()
                                ),
                            )
                        })?;
                        chunks.push(text.to_owned());
                    }

                    let out_idx = std::mem::take(idx);
                    Ok((path.to_string_lossy().into_owned(), chunks, out_idx))
                },
            )
            .collect();

        results.into_iter().collect()
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output
            .into_iter()
            .map(|(path, chunks, idx)| {
                let length = idx.len() as u32;
                FileTextChunkResult {
                    path,
                    chunks,
                    starts: Uint32Array::new(idx.starts),
                    ends: Uint32Array::new(idx.ends),
                    token_lens: Uint16Array::new(idx.token_lens),
                    kinds: Uint8Array::new(idx.kinds),
                    length,
                }
            })
            .collect())
    }
}

/// Single-pass asynchronous batch-parallel file chunking returning both UTF-8 chunk strings
/// and zero-copy TypedArray offsets/metadata from a single disk read/mmap per file.
#[napi(ts_return_type = "Promise<Array<FileTextChunkResult>>")]
pub fn chunk_files_text(
    paths: Vec<String>,
    options: Option<ChunkOptions>,
) -> Result<AsyncTask<ChunkFilesTextTask>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "auto")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let path_bufs = paths.into_iter().map(PathBuf::from).collect();

    Ok(AsyncTask::new(ChunkFilesTextTask {
        paths: path_bufs,
        config,
        mode,
        tokenizer,
    }))
}
