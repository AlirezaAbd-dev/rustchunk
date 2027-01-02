use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use rayon::prelude::*;
use rustchunk_ast::{AstLanguage, AstSplitter};
use rustchunk_core::io::{load_file, IoError, ReusableBuffer};
use rustchunk_core::merge::merge_spans;
use rustchunk_core::metadata::compute_markdown_table_headers;
use rustchunk_core::parallel::{
    chunk_files_parallel, chunk_large_slice_parallel, chunk_large_slice_parallel_with_metadata,
};
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{
    chunk_bytes, diff_chunks as core_diff_chunks, materialize_chunk_text, ChunkConfig, ChunkError,
    ChunkIndex, ChunkKind, ChunkMeta, HtmlSplitter, JsonSplitter, Splitter, TokenSizer,
};
use rustchunk_token::FastSimdEstimator;

/// Options controlling token budget, overlap, splitting mode, and tokenizer backend.
#[napi(object)]
pub struct ChunkOptions {
    pub max_tokens: Option<u32>,
    pub overlap: Option<u32>,
    pub min_tokens: Option<u32>,
    pub mode: Option<String>,
    pub tokenizer: Option<String>,
    pub tokenizer_path: Option<String>,
    pub tokenizer_json: Option<Either<String, Buffer>>,
    pub include_metadata: Option<bool>,
}

/// Zero-copy chunk index exposing TypedArray columns backed directly by Rust `Vec` allocations,
/// plus optional structural metadata fields populated when `includeMetadata: true`.
#[napi(object)]
pub struct ChunkResult {
    pub starts: Uint32Array,
    pub ends: Uint32Array,
    pub token_lens: Uint16Array,
    pub kinds: Uint8Array,
    pub line_starts: Option<Uint32Array>,
    pub line_ends: Option<Uint32Array>,
    pub hashes: Option<BigUint64Array>,
    pub symbols: Option<Vec<Option<String>>>,
    pub parent_symbols: Option<Vec<Option<String>>>,
    pub heading_paths: Option<Vec<Vec<String>>>,
    pub table_headers: Option<Vec<Option<String>>>,
}

type ConvertedMeta = (
    Option<Uint32Array>,
    Option<Uint32Array>,
    Option<BigUint64Array>,
    Option<Vec<Option<String>>>,
    Option<Vec<Option<String>>>,
    Option<Vec<Vec<String>>>,
    Option<Vec<Option<String>>>,
);

fn convert_meta(meta: Option<ChunkMeta>, len: usize) -> ConvertedMeta {
    match meta {
        None => (None, None, None, None, None, None, None),
        Some(m) => {
            let symbols: Vec<Option<String>> =
                (0..len).map(|i| m.symbol(i).map(str::to_owned)).collect();
            let parent_symbols: Vec<Option<String>> = (0..len)
                .map(|i| m.parent_symbol(i).map(str::to_owned))
                .collect();
            let heading_paths: Vec<Vec<String>> = (0..len)
                .map(|i| m.heading_path(i).into_iter().map(str::to_owned).collect())
                .collect();
            let table_headers: Vec<Option<String>> = (0..len)
                .map(|i| m.table_header(i).map(str::to_owned))
                .collect();
            (
                Some(Uint32Array::new(m.line_starts)),
                Some(Uint32Array::new(m.line_ends)),
                Some(BigUint64Array::new(m.hashes)),
                Some(symbols),
                Some(parent_symbols),
                Some(heading_paths),
                Some(table_headers),
            )
        }
    }
}

impl ChunkResult {
    fn from_index(index: ChunkIndex) -> Self {
        Self {
            starts: Uint32Array::new(index.starts),
            ends: Uint32Array::new(index.ends),
            token_lens: Uint16Array::new(index.token_lens),
            kinds: Uint8Array::new(index.kinds),
            line_starts: None,
            line_ends: None,
            hashes: None,
            symbols: None,
            parent_symbols: None,
            heading_paths: None,
            table_headers: None,
        }
    }

    fn from_index_and_meta(index: ChunkIndex, meta: Option<ChunkMeta>) -> Self {
        let len = index.len();
        let (line_starts, line_ends, hashes, symbols, parent_symbols, heading_paths, table_headers) =
            convert_meta(meta, len);
        Self {
            starts: Uint32Array::new(index.starts),
            ends: Uint32Array::new(index.ends),
            token_lens: Uint16Array::new(index.token_lens),
            kinds: Uint8Array::new(index.kinds),
            line_starts,
            line_ends,
            hashes,
            symbols,
            parent_symbols,
            heading_paths,
            table_headers,
        }
    }
}

/// Packed CSR batch result returned by `chunkFilesFlat`.
///
/// File `i` owns chunk indices `[fileOffsets[i], fileOffsets[i + 1])` in every
/// flat column array. Only 6 TypedArrays (or 9 with `includeMetadata: true`) are
/// allocated across the entire batch instead of per-file N-API buffers.
#[napi(object)]
pub struct FlatFileChunksResult {
    pub paths: Vec<String>,
    pub bytes: Uint32Array,
    pub file_offsets: Uint32Array,
    pub starts: Uint32Array,
    pub ends: Uint32Array,
    pub token_lens: Uint16Array,
    pub kinds: Uint8Array,
    pub line_starts: Option<Uint32Array>,
    pub line_ends: Option<Uint32Array>,
    pub hashes: Option<BigUint64Array>,
    pub symbols: Option<Vec<Option<String>>>,
    pub parent_symbols: Option<Vec<Option<String>>>,
    pub heading_paths: Option<Vec<Vec<String>>>,
    pub table_headers: Option<Vec<Option<String>>>,
}

/// Packed CSR batch result returned by `chunkFilesTextFlat`.
///
/// Same flat CSR layout as `FlatFileChunksResult`, plus a flat `chunks` array
/// of UTF-8 strings materialized from the same single disk read/mmap per file.
#[napi(object)]
pub struct FlatFileTextChunksResult {
    pub paths: Vec<String>,
    pub bytes: Uint32Array,
    pub file_offsets: Uint32Array,
    pub chunks: Vec<String>,
    pub starts: Uint32Array,
    pub ends: Uint32Array,
    pub token_lens: Uint16Array,
    pub kinds: Uint8Array,
    pub line_starts: Option<Uint32Array>,
    pub line_ends: Option<Uint32Array>,
    pub hashes: Option<BigUint64Array>,
    pub symbols: Option<Vec<Option<String>>>,
    pub parent_symbols: Option<Vec<Option<String>>>,
    pub heading_paths: Option<Vec<Vec<String>>>,
    pub table_headers: Option<Vec<Option<String>>>,
}

/// Zero-copy incremental diff result exposing `Uint32Array` index columns.
#[napi(object)]
pub struct ChunkDiffResult {
    pub added: Uint32Array,
    pub removed: Uint32Array,
    pub unchanged_old: Uint32Array,
    pub unchanged_new: Uint32Array,
}

fn bigint_list_to_u64(input: Either<BigUint64Array, Vec<BigInt>>) -> Result<Vec<u64>> {
    match input {
        Either::A(arr) => Ok(arr.as_ref().to_vec()),
        Either::B(list) => {
            let mut out = Vec::with_capacity(list.len());
            for bi in list {
                let (signed, val, lossless) = bi.get_u64();
                if signed || !lossless {
                    return Err(Error::new(
                        Status::InvalidArg,
                        "chunk hashes must be unsigned 64-bit integers (0..=2^64-1)",
                    ));
                }
                out.push(val);
            }
            Ok(out)
        }
    }
}

/// Computes an incremental multiset diff between two sequences of 64-bit `xxh3` chunk hashes.
#[napi]
pub fn diff_chunks(
    old_hashes: Either<BigUint64Array, Vec<BigInt>>,
    new_hashes: Either<BigUint64Array, Vec<BigInt>>,
) -> Result<ChunkDiffResult> {
    let old_vec = bigint_list_to_u64(old_hashes)?;
    let new_vec = bigint_list_to_u64(new_hashes)?;
    let diff = core_diff_chunks(&old_vec, &new_vec);
    Ok(ChunkDiffResult {
        added: Uint32Array::new(diff.added),
        removed: Uint32Array::new(diff.removed),
        unchanged_old: Uint32Array::new(diff.unchanged_old),
        unchanged_new: Uint32Array::new(diff.unchanged_new),
    })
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
        "auto" | "text" | "markdown" | "html" | "htm" | "json" | "openapi" | "code" => Ok(mode),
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
        "heuristic" | "cl100k" | "o200k" | "hf" => Ok(tok),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unsupported tokenizer: {other} (expected 'heuristic', 'cl100k', 'o200k', or 'hf')"
            ),
        )),
    }
}

fn extract_hf_options(
    options: Option<&ChunkOptions>,
    tokenizer: &str,
) -> Result<(Option<String>, Option<Vec<u8>>)> {
    let tokenizer_path = options.and_then(|o| o.tokenizer_path.clone());
    let tokenizer_json = options.and_then(|o| {
        o.tokenizer_json.as_ref().map(|v| match v {
            Either::A(s) => s.as_bytes().to_vec(),
            Either::B(buf) => buf.as_ref().to_vec(),
        })
    });
    if tokenizer_path.is_some() && tokenizer_json.is_some() {
        return Err(Error::new(
            Status::InvalidArg,
            "cannot specify both tokenizerPath and tokenizerJson",
        ));
    }
    if (tokenizer_path.is_some() || tokenizer_json.is_some())
        && tokenizer != "hf"
        && tokenizer != "heuristic"
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "tokenizer '{tokenizer}' cannot be combined with tokenizerPath or tokenizerJson"
            ),
        ));
    }
    if tokenizer == "hf" && tokenizer_path.is_none() && tokenizer_json.is_none() {
        return Err(Error::new(
            Status::InvalidArg,
            "tokenizer 'hf' requires tokenizerPath or tokenizerJson",
        ));
    }
    Ok((tokenizer_path, tokenizer_json))
}

fn build_sizer_with_hf(
    tokenizer: &str,
    tokenizer_path: Option<&str>,
    tokenizer_json: Option<&[u8]>,
) -> Result<Box<dyn TokenSizer>> {
    if tokenizer_path.is_some() || tokenizer_json.is_some() {
        #[cfg(feature = "hf-tokenizer")]
        {
            return if let Some(path) = tokenizer_path {
                rustchunk_token::hf::load_cached_hf_tokenizer_file(path)
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(|e| Error::new(Status::InvalidArg, e))
            } else {
                let bytes = tokenizer_json.expect("checked is_some");
                rustchunk_token::hf::load_cached_hf_tokenizer_bytes(bytes)
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(|e| Error::new(Status::InvalidArg, e))
            };
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            return Err(Error::new(
                Status::InvalidArg,
                "tokenizerPath/tokenizerJson requires building rustchunk-node with the 'hf-tokenizer' feature",
            ));
        }
    }
    build_sizer(tokenizer)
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
        "html" | "htm" => {
            HtmlSplitter::new(config).split_into(bytes, sizer, &mut merged);
        }
        "json" | "openapi" => {
            JsonSplitter::new(config).split_into(bytes, sizer, &mut merged);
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
        "html" | "htm" => Box::new(HtmlSplitter::new(config)),
        "json" | "openapi" => Box::new(JsonSplitter::new(config)),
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
                if ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm") {
                    return Box::new(HtmlSplitter::new(config));
                }
                if ext.eq_ignore_ascii_case("json") {
                    return Box::new(JsonSplitter::new(config));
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
    input: &'a Either3<BufferSlice<'a>, Uint8ArraySlice<'a>, String>,
) -> &'a [u8] {
    match input {
        Either3::A(buf) => buf.as_ref(),
        Either3::B(arr) => arr.as_ref(),
        Either3::C(s) => s.as_bytes(),
    }
}

fn run_chunk_with_metadata(
    bytes: &[u8],
    config: ChunkConfig,
    mode: &str,
    sizer: &dyn TokenSizer,
) -> Result<(ChunkIndex, ChunkMeta)> {
    rustchunk_core::validate_input_len(bytes.len()).map_err(map_chunk_error)?;
    match mode {
        "text" | "code" => {
            let sp = TextSplitter::new(false, config);
            chunk_large_slice_parallel_with_metadata(bytes, &sp, sizer, &config)
                .map_err(map_chunk_error)
        }
        "markdown" | "auto" => {
            let sp = TextSplitter::new(true, config);
            chunk_large_slice_parallel_with_metadata(bytes, &sp, sizer, &config)
                .map_err(map_chunk_error)
        }
        "html" | "htm" => HtmlSplitter::new(config)
            .split_with_metadata(bytes, sizer)
            .map_err(map_chunk_error),
        "json" | "openapi" => JsonSplitter::new(config)
            .split_with_metadata(bytes, sizer)
            .map_err(map_chunk_error),
        other => {
            if let Some(lang) = AstLanguage::from_name(other) {
                AstSplitter::new(lang, config)
                    .split_with_metadata(bytes, &config, sizer)
                    .map_err(map_chunk_error)
            } else {
                Err(Error::new(
                    Status::InvalidArg,
                    format!("unsupported mode: {other}"),
                ))
            }
        }
    }
}

fn split_file_with_metadata(
    path: &Path,
    mode: &str,
    bytes: &[u8],
    config: ChunkConfig,
    sizer: &dyn TokenSizer,
) -> Result<(ChunkIndex, ChunkMeta)> {
    match mode {
        "text" => TextSplitter::new(false, config)
            .split_with_metadata(bytes, sizer)
            .map_err(map_chunk_error),
        "markdown" => TextSplitter::new(true, config)
            .split_with_metadata(bytes, sizer)
            .map_err(map_chunk_error),
        "html" | "htm" => HtmlSplitter::new(config)
            .split_with_metadata(bytes, sizer)
            .map_err(map_chunk_error),
        "json" | "openapi" => JsonSplitter::new(config)
            .split_with_metadata(bytes, sizer)
            .map_err(map_chunk_error),
        "code" => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return AstSplitter::new(lang, config)
                        .split_with_metadata(bytes, &config, sizer)
                        .map_err(map_chunk_error);
                }
            }
            TextSplitter::new(false, config)
                .split_with_metadata(bytes, sizer)
                .map_err(map_chunk_error)
        }
        "auto" => {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return AstSplitter::new(lang, config)
                        .split_with_metadata(bytes, &config, sizer)
                        .map_err(map_chunk_error);
                }
                if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
                    return TextSplitter::new(true, config)
                        .split_with_metadata(bytes, sizer)
                        .map_err(map_chunk_error);
                }
                if ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm") {
                    return HtmlSplitter::new(config)
                        .split_with_metadata(bytes, sizer)
                        .map_err(map_chunk_error);
                }
                if ext.eq_ignore_ascii_case("json") {
                    return JsonSplitter::new(config)
                        .split_with_metadata(bytes, sizer)
                        .map_err(map_chunk_error);
                }
            }
            TextSplitter::new(false, config)
                .split_with_metadata(bytes, sizer)
                .map_err(map_chunk_error)
        }
        other => {
            if let Some(lang) = AstLanguage::from_name(other) {
                AstSplitter::new(lang, config)
                    .split_with_metadata(bytes, &config, sizer)
                    .map_err(map_chunk_error)
            } else {
                TextSplitter::new(false, config)
                    .split_with_metadata(bytes, sizer)
                    .map_err(map_chunk_error)
            }
        }
    }
}

/// Synchronous zero-copy offset chunking.
///
/// Borrows `Buffer`/`Uint8Array` input bytes directly without copying and returns
/// TypedArray columns backed by Rust allocations.
#[napi]
pub fn chunk_offsets_sync(
    input: Either3<BufferSlice<'_>, Uint8ArraySlice<'_>, String>,
    options: Option<ChunkOptions>,
) -> Result<ChunkResult> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "markdown")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let (tok_path, tok_json) = extract_hf_options(options.as_ref(), &tokenizer)?;
    let include_metadata = options
        .as_ref()
        .and_then(|o| o.include_metadata)
        .unwrap_or(false);
    let sizer = build_sizer_with_hf(&tokenizer, tok_path.as_deref(), tok_json.as_deref())?;
    let bytes = input_as_bytes(&input);
    if include_metadata {
        let (idx, meta) = run_chunk_with_metadata(bytes, config, &mode, sizer.as_ref())?;
        Ok(ChunkResult::from_index_and_meta(idx, Some(meta)))
    } else {
        let idx = run_chunk(bytes, config, &mode, sizer.as_ref())?;
        Ok(ChunkResult::from_index(idx))
    }
}

/// Synchronous chunking returning UTF-8 string slices.
#[napi]
pub fn chunk_text_sync(
    input: Either3<BufferSlice<'_>, Uint8ArraySlice<'_>, String>,
    options: Option<ChunkOptions>,
) -> Result<Vec<String>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "markdown")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let (tok_path, tok_json) = extract_hf_options(options.as_ref(), &tokenizer)?;
    let sizer = build_sizer_with_hf(&tokenizer, tok_path.as_deref(), tok_json.as_deref())?;
    let bytes = input_as_bytes(&input);
    let idx = run_chunk(bytes, config, &mode, sizer.as_ref())?;
    let table_meta = if idx.kinds.contains(&(ChunkKind::Table as u8)) {
        let mut m = ChunkMeta::new();
        compute_markdown_table_headers(bytes, &idx, &mut m);
        Some(m)
    } else {
        None
    };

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
        std::str::from_utf8(slice).map_err(|err| {
            Error::new(
                Status::InvalidArg,
                format!("chunk {i} is not valid UTF-8: {err}"),
            )
        })?;
        out.push(materialize_chunk_text(bytes, &idx, table_meta.as_ref(), i).into_owned());
    }
    Ok(out)
}

pub struct ChunkOffsetsTask {
    bytes: Vec<u8>,
    config: ChunkConfig,
    mode: String,
    tokenizer: String,
    tokenizer_path: Option<String>,
    tokenizer_json: Option<Vec<u8>>,
    include_metadata: bool,
}

impl Task for ChunkOffsetsTask {
    type Output = (ChunkIndex, Option<ChunkMeta>);
    type JsValue = ChunkResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let sizer = build_sizer_with_hf(
            &self.tokenizer,
            self.tokenizer_path.as_deref(),
            self.tokenizer_json.as_deref(),
        )?;
        if self.include_metadata {
            let (idx, meta) =
                run_chunk_with_metadata(&self.bytes, self.config, &self.mode, sizer.as_ref())?;
            Ok((idx, Some(meta)))
        } else {
            let idx = run_chunk(&self.bytes, self.config, &self.mode, sizer.as_ref())?;
            Ok((idx, None))
        }
    }

    fn resolve(&mut self, _env: Env, (idx, meta): Self::Output) -> Result<Self::JsValue> {
        Ok(ChunkResult::from_index_and_meta(idx, meta))
    }
}

/// Asynchronous offset chunking executing on the libuv worker pool.
///
/// Copies input bytes on the JS thread before dispatching to the worker thread so
/// shared JS `Buffer`/`Uint8Array` memory is never read off-thread.
#[napi(ts_return_type = "Promise<ChunkResult>")]
pub fn chunk_offsets(
    input: Either3<BufferSlice<'_>, Uint8ArraySlice<'_>, String>,
    options: Option<ChunkOptions>,
) -> Result<AsyncTask<ChunkOffsetsTask>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "markdown")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let (tokenizer_path, tokenizer_json) = extract_hf_options(options.as_ref(), &tokenizer)?;
    let include_metadata = options
        .as_ref()
        .and_then(|o| o.include_metadata)
        .unwrap_or(false);
    // Copy onto an owned Vec on the JS thread before executing off-thread.
    let bytes = input_as_bytes(&input).to_vec();

    Ok(AsyncTask::new(ChunkOffsetsTask {
        bytes,
        config,
        mode,
        tokenizer,
        tokenizer_path,
        tokenizer_json,
        include_metadata,
    }))
}

type FileMetaEntry = (String, u32, ChunkIndex, Option<ChunkMeta>);
type FileTextMetaEntry = (String, Vec<String>, ChunkIndex, Option<ChunkMeta>);

pub struct PackedFlatChunks {
    paths: Vec<String>,
    bytes: Vec<u32>,
    file_offsets: Vec<u32>,
    starts: Vec<u32>,
    ends: Vec<u32>,
    token_lens: Vec<u16>,
    kinds: Vec<u8>,
    meta: Option<PackedFlatMeta>,
}

pub struct PackedFlatMeta {
    line_starts: Vec<u32>,
    line_ends: Vec<u32>,
    hashes: Vec<u64>,
    symbols: Vec<Option<String>>,
    parent_symbols: Vec<Option<String>>,
    heading_paths: Vec<Vec<String>>,
    table_headers: Vec<Option<String>>,
}

pub struct PackedFlatTextChunks {
    base: PackedFlatChunks,
    chunks: Vec<String>,
}

fn pack_entries(
    entries: Vec<(String, u32, ChunkIndex, Option<ChunkMeta>)>,
    include_metadata: bool,
) -> Result<PackedFlatChunks> {
    let n_files = entries.len();
    let total_chunks: usize = entries.iter().map(|(_, _, idx, _)| idx.len()).sum();
    u32::try_from(total_chunks).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("total chunk count {total_chunks} exceeds u32::MAX"),
        )
    })?;

    let mut paths = Vec::with_capacity(n_files);
    let mut bytes = Vec::with_capacity(n_files);
    let mut file_offsets = Vec::with_capacity(n_files + 1);
    file_offsets.push(0u32);

    let mut starts = Vec::with_capacity(total_chunks);
    let mut ends = Vec::with_capacity(total_chunks);
    let mut token_lens = Vec::with_capacity(total_chunks);
    let mut kinds = Vec::with_capacity(total_chunks);

    let mut meta = include_metadata.then(|| PackedFlatMeta {
        line_starts: Vec::with_capacity(total_chunks),
        line_ends: Vec::with_capacity(total_chunks),
        hashes: Vec::with_capacity(total_chunks),
        symbols: Vec::with_capacity(total_chunks),
        parent_symbols: Vec::with_capacity(total_chunks),
        heading_paths: Vec::with_capacity(total_chunks),
        table_headers: Vec::with_capacity(total_chunks),
    });

    for (path, file_bytes, idx, file_meta) in entries {
        let len = idx.len();
        paths.push(path);
        bytes.push(file_bytes);
        starts.extend_from_slice(&idx.starts);
        ends.extend_from_slice(&idx.ends);
        token_lens.extend_from_slice(&idx.token_lens);
        kinds.extend_from_slice(&idx.kinds);
        file_offsets.push(starts.len() as u32);

        if let Some(ref mut pm) = meta {
            if let Some(m) = file_meta {
                pm.line_starts.extend_from_slice(&m.line_starts);
                pm.line_ends.extend_from_slice(&m.line_ends);
                pm.hashes.extend_from_slice(&m.hashes);
                for i in 0..len {
                    pm.symbols.push(m.symbol(i).map(str::to_owned));
                    pm.parent_symbols
                        .push(m.parent_symbol(i).map(str::to_owned));
                    pm.heading_paths
                        .push(m.heading_path(i).into_iter().map(str::to_owned).collect());
                    pm.table_headers.push(m.table_header(i).map(str::to_owned));
                }
            } else {
                pm.line_starts.resize(pm.line_starts.len() + len, 0);
                pm.line_ends.resize(pm.line_ends.len() + len, 0);
                pm.hashes.resize(pm.hashes.len() + len, 0);
                pm.symbols.resize_with(pm.symbols.len() + len, || None);
                pm.parent_symbols
                    .resize_with(pm.parent_symbols.len() + len, || None);
                pm.heading_paths
                    .resize_with(pm.heading_paths.len() + len, Vec::new);
                pm.table_headers
                    .resize_with(pm.table_headers.len() + len, || None);
            }
        }
    }

    Ok(PackedFlatChunks {
        paths,
        bytes,
        file_offsets,
        starts,
        ends,
        token_lens,
        kinds,
        meta,
    })
}

pub struct ChunkFilesFlatTask {
    paths: Vec<PathBuf>,
    config: ChunkConfig,
    mode: String,
    tokenizer: String,
    tokenizer_path: Option<String>,
    tokenizer_json: Option<Vec<u8>>,
    include_metadata: bool,
}

impl Task for ChunkFilesFlatTask {
    type Output = PackedFlatChunks;
    type JsValue = FlatFileChunksResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let sizer = build_sizer_with_hf(
            &self.tokenizer,
            self.tokenizer_path.as_deref(),
            self.tokenizer_json.as_deref(),
        )?;
        let config = self.config;
        let mode = &self.mode;

        if self.include_metadata {
            let results: Vec<Result<FileMetaEntry>> = self
                .paths
                .par_iter()
                .map_init(
                    || ReusableBuffer::with_capacity(64 * 1024),
                    |buf, path| {
                        let view =
                            load_file(path, buf).map_err(|e| map_chunk_error(ChunkError::Io(e)))?;
                        let bytes = u32::try_from(view.len()).map_err(|_| {
                            Error::new(
                                Status::InvalidArg,
                                format!("file exceeds u32::MAX bytes: {}", path.display()),
                            )
                        })?;
                        let (idx, meta) =
                            split_file_with_metadata(path, mode, &view, config, sizer.as_ref())?;
                        Ok((path.to_string_lossy().into_owned(), bytes, idx, Some(meta)))
                    },
                )
                .collect();
            let entries: Vec<FileMetaEntry> = results.into_iter().collect::<Result<_>>()?;
            return pack_entries(entries, true);
        }

        let results = chunk_files_parallel(&self.paths, sizer.as_ref(), &config, true, |path| {
            make_file_splitter(path, mode, config)
        });

        let mut entries = Vec::with_capacity(results.len());
        for res in results {
            let info = res.map_err(map_chunk_error)?;
            let bytes = u32::try_from(info.bytes).map_err(|_| {
                Error::new(
                    Status::InvalidArg,
                    format!("file exceeds u32::MAX bytes: {}", info.path.display()),
                )
            })?;
            entries.push((
                info.path.to_string_lossy().into_owned(),
                bytes,
                info.index.unwrap_or_default(),
                None,
            ));
        }
        pack_entries(entries, false)
    }

    fn resolve(&mut self, _env: Env, packed: Self::Output) -> Result<Self::JsValue> {
        let (line_starts, line_ends, hashes, symbols, parent_symbols, heading_paths, table_headers) =
            match packed.meta {
                None => (None, None, None, None, None, None, None),
                Some(m) => (
                    Some(Uint32Array::new(m.line_starts)),
                    Some(Uint32Array::new(m.line_ends)),
                    Some(BigUint64Array::new(m.hashes)),
                    Some(m.symbols),
                    Some(m.parent_symbols),
                    Some(m.heading_paths),
                    Some(m.table_headers),
                ),
            };
        Ok(FlatFileChunksResult {
            paths: packed.paths,
            bytes: Uint32Array::new(packed.bytes),
            file_offsets: Uint32Array::new(packed.file_offsets),
            starts: Uint32Array::new(packed.starts),
            ends: Uint32Array::new(packed.ends),
            token_lens: Uint16Array::new(packed.token_lens),
            kinds: Uint8Array::new(packed.kinds),
            line_starts,
            line_ends,
            hashes,
            symbols,
            parent_symbols,
            heading_paths,
            table_headers,
        })
    }
}

/// Asynchronous batch-parallel file chunking returning a packed CSR flat batch.
///
/// Transfers only 6 TypedArrays (or 9 with `includeMetadata: true`) across N-API
/// regardless of file count, eliminating per-file TypedArray finalizer overhead.
#[napi(ts_return_type = "Promise<FlatFileChunksResult>")]
pub fn chunk_files_flat(
    paths: Vec<String>,
    options: Option<ChunkOptions>,
) -> Result<AsyncTask<ChunkFilesFlatTask>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "auto")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let (tokenizer_path, tokenizer_json) = extract_hf_options(options.as_ref(), &tokenizer)?;
    let include_metadata = options
        .as_ref()
        .and_then(|o| o.include_metadata)
        .unwrap_or(false);
    let path_bufs = paths.into_iter().map(PathBuf::from).collect();

    Ok(AsyncTask::new(ChunkFilesFlatTask {
        paths: path_bufs,
        config,
        mode,
        tokenizer,
        tokenizer_path,
        tokenizer_json,
        include_metadata,
    }))
}

pub struct ChunkFilesTextFlatTask {
    paths: Vec<PathBuf>,
    config: ChunkConfig,
    mode: String,
    tokenizer: String,
    tokenizer_path: Option<String>,
    tokenizer_json: Option<Vec<u8>>,
    include_metadata: bool,
}

impl Task for ChunkFilesTextFlatTask {
    type Output = PackedFlatTextChunks;
    type JsValue = FlatFileTextChunksResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let sizer = build_sizer_with_hf(
            &self.tokenizer,
            self.tokenizer_path.as_deref(),
            self.tokenizer_json.as_deref(),
        )?;
        let config = self.config;
        let mode = &self.mode;
        let include_metadata = self.include_metadata;

        let results: Vec<Result<(FileTextMetaEntry, u32)>> = self
            .paths
            .par_iter()
            .map_init(
                || (ReusableBuffer::with_capacity(64 * 1024), ChunkIndex::new()),
                |(buf, idx), path| {
                    let view =
                        load_file(path, buf).map_err(|e| map_chunk_error(ChunkError::Io(e)))?;
                    let bytes: &[u8] = &view;
                    let file_bytes = u32::try_from(bytes.len()).map_err(|_| {
                        Error::new(
                            Status::InvalidArg,
                            format!("file exceeds u32::MAX bytes: {}", path.display()),
                        )
                    })?;
                    let (out_idx, out_meta) = if include_metadata {
                        let (i, m) =
                            split_file_with_metadata(path, mode, bytes, config, sizer.as_ref())?;
                        (i, Some(m))
                    } else {
                        let splitter = make_file_splitter(path, mode, config);
                        chunk_bytes(bytes, splitter.as_ref(), sizer.as_ref(), &config, idx)
                            .map_err(map_chunk_error)?;
                        (std::mem::take(idx), None)
                    };

                    let table_header_meta = if out_meta.is_none()
                        && out_idx.kinds.contains(&(ChunkKind::Table as u8))
                    {
                        let mut m = ChunkMeta::new();
                        compute_markdown_table_headers(bytes, &out_idx, &mut m);
                        Some(m)
                    } else {
                        None
                    };
                    let active_meta = out_meta.as_ref().or(table_header_meta.as_ref());

                    let mut chunks = Vec::with_capacity(out_idx.len());
                    for i in 0..out_idx.len() {
                        let s = out_idx.starts[i] as usize;
                        let e = out_idx.ends[i] as usize;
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
                        std::str::from_utf8(slice).map_err(|err| {
                            Error::new(
                                Status::InvalidArg,
                                format!(
                                    "chunk {i} in {} is not valid UTF-8: {err}",
                                    path.display()
                                ),
                            )
                        })?;
                        chunks.push(
                            materialize_chunk_text(bytes, &out_idx, active_meta, i).into_owned(),
                        );
                    }

                    Ok((
                        (
                            path.to_string_lossy().into_owned(),
                            chunks,
                            out_idx,
                            out_meta,
                        ),
                        file_bytes,
                    ))
                },
            )
            .collect();

        let collected: Vec<(FileTextMetaEntry, u32)> =
            results.into_iter().collect::<Result<_>>()?;
        let total_chunks: usize = collected.iter().map(|((_, _, idx, _), _)| idx.len()).sum();
        let mut flat_chunks = Vec::with_capacity(total_chunks);
        let mut entries = Vec::with_capacity(collected.len());
        for ((path, chunks, idx, meta), file_bytes) in collected {
            flat_chunks.extend(chunks);
            entries.push((path, file_bytes, idx, meta));
        }
        let base = pack_entries(entries, include_metadata)?;
        Ok(PackedFlatTextChunks {
            base,
            chunks: flat_chunks,
        })
    }

    fn resolve(&mut self, _env: Env, packed: Self::Output) -> Result<Self::JsValue> {
        let base = packed.base;
        let (line_starts, line_ends, hashes, symbols, parent_symbols, heading_paths, table_headers) =
            match base.meta {
                None => (None, None, None, None, None, None, None),
                Some(m) => (
                    Some(Uint32Array::new(m.line_starts)),
                    Some(Uint32Array::new(m.line_ends)),
                    Some(BigUint64Array::new(m.hashes)),
                    Some(m.symbols),
                    Some(m.parent_symbols),
                    Some(m.heading_paths),
                    Some(m.table_headers),
                ),
            };
        Ok(FlatFileTextChunksResult {
            paths: base.paths,
            bytes: Uint32Array::new(base.bytes),
            file_offsets: Uint32Array::new(base.file_offsets),
            chunks: packed.chunks,
            starts: Uint32Array::new(base.starts),
            ends: Uint32Array::new(base.ends),
            token_lens: Uint16Array::new(base.token_lens),
            kinds: Uint8Array::new(base.kinds),
            line_starts,
            line_ends,
            hashes,
            symbols,
            parent_symbols,
            heading_paths,
            table_headers,
        })
    }
}

/// Single-pass asynchronous batch-parallel file chunking returning a packed CSR flat batch
/// with both UTF-8 chunk strings and TypedArray offsets/metadata.
#[napi(ts_return_type = "Promise<FlatFileTextChunksResult>")]
pub fn chunk_files_text_flat(
    paths: Vec<String>,
    options: Option<ChunkOptions>,
) -> Result<AsyncTask<ChunkFilesTextFlatTask>> {
    let config = validate_config(options.as_ref())?;
    let mode = resolve_mode(options.as_ref(), "auto")?;
    let tokenizer = resolve_tokenizer(options.as_ref())?;
    let (tokenizer_path, tokenizer_json) = extract_hf_options(options.as_ref(), &tokenizer)?;
    let include_metadata = options
        .as_ref()
        .and_then(|o| o.include_metadata)
        .unwrap_or(false);
    let path_bufs = paths.into_iter().map(PathBuf::from).collect();

    Ok(AsyncTask::new(ChunkFilesTextFlatTask {
        paths: path_bufs,
        config,
        mode,
        tokenizer,
        tokenizer_path,
        tokenizer_json,
        include_metadata,
    }))
}
