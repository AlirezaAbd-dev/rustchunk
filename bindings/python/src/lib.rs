use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString};
use rayon::prelude::*;
use rustchunk_ast::{AstLanguage, AstSplitter};
use rustchunk_core::io::{load_file, IoError, ReusableBuffer, MMAP_THRESHOLD};
use rustchunk_core::merge::merge_spans;
use rustchunk_core::metadata::compute_markdown_table_headers;
use rustchunk_core::parallel::{
    chunk_files_parallel, chunk_large_slice_parallel, chunk_large_slice_parallel_with_metadata,
};
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{
    diff_chunks as core_diff_chunks, materialize_chunk_text, ChunkConfig, ChunkDiff, ChunkError,
    ChunkIndex, ChunkKind, ChunkMeta, HtmlSplitter, JsonSplitter, Splitter, TokenSizer,
};
use rustchunk_token::FastSimdEstimator;

#[derive(Copy, Clone, Debug)]
enum ArrayKind {
    Starts,
    Ends,
    TokenLens,
    Kinds,
    LineStarts,
    LineEnds,
    Hashes,
    DiffAdded,
    DiffRemoved,
    DiffUnchangedOld,
    DiffUnchangedNew,
}

impl ArrayKind {
    #[inline]
    fn itemsize(self) -> isize {
        match self {
            Self::Hashes => std::mem::size_of::<u64>() as isize,
            Self::Starts
            | Self::Ends
            | Self::LineStarts
            | Self::LineEnds
            | Self::DiffAdded
            | Self::DiffRemoved
            | Self::DiffUnchangedOld
            | Self::DiffUnchangedNew => std::mem::size_of::<u32>() as isize,
            Self::TokenLens => std::mem::size_of::<u16>() as isize,
            Self::Kinds => std::mem::size_of::<u8>() as isize,
        }
    }

    #[inline]
    fn format_cstr(self) -> *const c_char {
        match self {
            Self::Hashes => b"Q\0".as_ptr() as *const c_char,
            Self::Starts
            | Self::Ends
            | Self::LineStarts
            | Self::LineEnds
            | Self::DiffAdded
            | Self::DiffRemoved
            | Self::DiffUnchangedOld
            | Self::DiffUnchangedNew => b"I\0".as_ptr() as *const c_char,
            Self::TokenLens => b"H\0".as_ptr() as *const c_char,
            Self::Kinds => b"B\0".as_ptr() as *const c_char,
        }
    }
}

enum BufferSource {
    Index(Arc<ChunkIndex>),
    Meta(Arc<ChunkMeta>),
    Diff(Arc<ChunkDiff>),
}

impl BufferSource {
    #[inline]
    fn ptr_and_len(&self, kind: ArrayKind) -> (*mut c_void, usize) {
        match (self, kind) {
            (Self::Index(index), ArrayKind::Starts) => {
                (index.starts.as_ptr() as *mut c_void, index.starts.len())
            }
            (Self::Index(index), ArrayKind::Ends) => {
                (index.ends.as_ptr() as *mut c_void, index.ends.len())
            }
            (Self::Index(index), ArrayKind::TokenLens) => (
                index.token_lens.as_ptr() as *mut c_void,
                index.token_lens.len(),
            ),
            (Self::Index(index), ArrayKind::Kinds) => {
                (index.kinds.as_ptr() as *mut c_void, index.kinds.len())
            }
            (Self::Meta(meta), ArrayKind::LineStarts) => (
                meta.line_starts.as_ptr() as *mut c_void,
                meta.line_starts.len(),
            ),
            (Self::Meta(meta), ArrayKind::LineEnds) => {
                (meta.line_ends.as_ptr() as *mut c_void, meta.line_ends.len())
            }
            (Self::Meta(meta), ArrayKind::Hashes) => {
                (meta.hashes.as_ptr() as *mut c_void, meta.hashes.len())
            }
            (Self::Diff(diff), ArrayKind::DiffAdded) => {
                (diff.added.as_ptr() as *mut c_void, diff.added.len())
            }
            (Self::Diff(diff), ArrayKind::DiffRemoved) => {
                (diff.removed.as_ptr() as *mut c_void, diff.removed.len())
            }
            (Self::Diff(diff), ArrayKind::DiffUnchangedOld) => (
                diff.unchanged_old.as_ptr() as *mut c_void,
                diff.unchanged_old.len(),
            ),
            (Self::Diff(diff), ArrayKind::DiffUnchangedNew) => (
                diff.unchanged_new.as_ptr() as *mut c_void,
                diff.unchanged_new.len(),
            ),
            _ => unreachable!("mismatched BufferSource and ArrayKind"),
        }
    }
}

/// Zero-copy read-only Python Buffer Protocol view over a single SoA column of `ChunkIndex`
/// or `ChunkMeta`.
#[pyclass(frozen)]
pub struct BufferView {
    source: BufferSource,
    kind: ArrayKind,
    // Heap-boxed so shape & strides pointers stay valid for the lifetime of this object.
    shape_strides: Box<[isize; 2]>,
}

impl BufferView {
    fn from_index(index: Arc<ChunkIndex>, kind: ArrayKind) -> Self {
        let source = BufferSource::Index(index);
        let (_, count) = source.ptr_and_len(kind);
        let itemsize = kind.itemsize();
        Self {
            source,
            kind,
            shape_strides: Box::new([count as isize, itemsize]),
        }
    }

    fn from_meta(meta: Arc<ChunkMeta>, kind: ArrayKind) -> Self {
        let source = BufferSource::Meta(meta);
        let (_, count) = source.ptr_and_len(kind);
        let itemsize = kind.itemsize();
        Self {
            source,
            kind,
            shape_strides: Box::new([count as isize, itemsize]),
        }
    }

    fn from_diff(diff: Arc<ChunkDiff>, kind: ArrayKind) -> Self {
        let source = BufferSource::Diff(diff);
        let (_, count) = source.ptr_and_len(kind);
        let itemsize = kind.itemsize();
        Self {
            source,
            kind,
            shape_strides: Box::new([count as isize, itemsize]),
        }
    }
}

#[pymethods]
impl BufferView {
    fn __len__(&self) -> usize {
        self.source.ptr_and_len(self.kind).1
    }

    /// Exports a read-only 1D contiguous buffer view following PEP 3118 / Stable ABI (abi3-py311).
    ///
    /// # Safety
    /// `view` must be a valid, non-null pointer to an uninitialized `ffi::Py_buffer` supplied by
    /// CPython's buffer protocol machinery.
    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("null Py_buffer pointer"));
        }
        if (flags & ffi::PyBUF_WRITABLE) != 0 {
            return Err(PyBufferError::new_err("buffer is read-only"));
        }

        let (buf_ptr, count) = slf.source.ptr_and_len(slf.kind);
        let itemsize = slf.kind.itemsize();
        let byte_len = (count as isize) * itemsize;

        // SAFETY: `view` was verified non-null above. `slf.source` is held alive by `view.obj`
        // (whose refcount is incremented below), and `slf.shape_strides` is heap-boxed inside
        // `slf` so both pointers remain valid until `__releasebuffer__` / `Py_DECREF(view.obj)`.
        unsafe {
            (*view).buf = buf_ptr;
            (*view).len = byte_len;
            (*view).itemsize = itemsize;
            (*view).readonly = 1;
            (*view).ndim = 1;
            (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 {
                slf.kind.format_cstr() as *mut c_char
            } else {
                ptr::null_mut()
            };
            (*view).shape = &slf.shape_strides[0] as *const isize as *mut isize;
            (*view).strides = &slf.shape_strides[1] as *const isize as *mut isize;
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
            (*view).obj = slf.as_ptr();
            ffi::Py_INCREF((*view).obj);
        }

        Ok(())
    }

    /// Releases a previously exported buffer view.
    ///
    /// # Safety
    /// CPython balances `__getbuffer__` with `__releasebuffer__` and decrefs `view.obj` after
    /// this method returns; no extra heap allocation is owned by `internal`.
    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}
}

/// Zero-copy chunk index exposing read-only `starts`, `ends`, `token_lens`, and `kinds` buffers,
/// plus optional structural metadata views when `include_metadata=True`.
#[pyclass(frozen)]
pub struct ChunkResult {
    index: Arc<ChunkIndex>,
    meta: Option<Arc<ChunkMeta>>,
}

impl ChunkResult {
    fn from_index(index: ChunkIndex) -> Self {
        Self {
            index: Arc::new(index),
            meta: None,
        }
    }

    fn from_index_and_meta(index: ChunkIndex, meta: ChunkMeta) -> Self {
        Self {
            index: Arc::new(index),
            meta: Some(Arc::new(meta)),
        }
    }
}

/// Builds a Python `list[str]` directly via `PyList_New` + `PyList_SET_ITEM`,
/// avoiding intermediate Rust `String` or `Vec` allocations.
fn build_py_str_list<'py>(
    py: Python<'py>,
    text: &str,
    idx: &ChunkIndex,
) -> PyResult<Bound<'py, PyList>> {
    let n = idx.len();
    // SAFETY: `PyList_New` returns a newly allocated owned list reference or null on OOM.
    // Every slot `0..n` is initialized via `PyList_SET_ITEM`, which steals the new reference
    // returned by `PyString::new(...).into_ptr()`.
    unsafe {
        let list_ptr = ffi::PyList_New(n as isize);
        if list_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        for i in 0..n {
            let s = idx.starts[i] as usize;
            let e = idx.ends[i] as usize;
            let item = PyString::new(py, &text[s..e]);
            ffi::PyList_SetItem(list_ptr, i as isize, item.into_ptr());
        }
        Ok(Bound::from_owned_ptr(py, list_ptr).downcast_into_unchecked::<PyList>())
    }
}

/// Builds a Python `list[bytes]` directly via `PyList_New` + `PyList_SET_ITEM`,
/// avoiding UTF-8 -> UCS-2/UCS-4 decoding and intermediate Rust allocations.
fn build_py_bytes_list<'py>(
    py: Python<'py>,
    data: &[u8],
    idx: &ChunkIndex,
) -> PyResult<Bound<'py, PyList>> {
    let n = idx.len();
    // SAFETY: `PyList_New` returns a newly allocated owned list reference or null on OOM.
    // Every slot `0..n` is initialized via `PyList_SET_ITEM`, which steals the new reference
    // returned by `PyBytes::new(...).into_ptr()`.
    unsafe {
        let list_ptr = ffi::PyList_New(n as isize);
        if list_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        for i in 0..n {
            let s = idx.starts[i] as usize;
            let e = idx.ends[i] as usize;
            let item = PyBytes::new(py, &data[s..e]);
            ffi::PyList_SetItem(list_ptr, i as isize, item.into_ptr());
        }
        Ok(Bound::from_owned_ptr(py, list_ptr).downcast_into_unchecked::<PyList>())
    }
}

/// Materializes chunk substrings directly from the original UTF-8 byte buffer
/// into a Python list without intermediate Rust `String` allocations.
#[pymethods]
impl ChunkResult {
    #[getter]
    fn starts(&self) -> BufferView {
        BufferView::from_index(Arc::clone(&self.index), ArrayKind::Starts)
    }

    #[getter]
    fn ends(&self) -> BufferView {
        BufferView::from_index(Arc::clone(&self.index), ArrayKind::Ends)
    }

    #[getter]
    fn token_lens(&self) -> BufferView {
        BufferView::from_index(Arc::clone(&self.index), ArrayKind::TokenLens)
    }

    #[getter]
    fn kinds(&self) -> BufferView {
        BufferView::from_index(Arc::clone(&self.index), ArrayKind::Kinds)
    }

    #[getter]
    fn line_starts(&self) -> Option<BufferView> {
        self.meta
            .as_ref()
            .map(|m| BufferView::from_meta(Arc::clone(m), ArrayKind::LineStarts))
    }

    #[getter]
    fn line_ends(&self) -> Option<BufferView> {
        self.meta
            .as_ref()
            .map(|m| BufferView::from_meta(Arc::clone(m), ArrayKind::LineEnds))
    }

    #[getter]
    fn hashes(&self) -> Option<BufferView> {
        self.meta
            .as_ref()
            .map(|m| BufferView::from_meta(Arc::clone(m), ArrayKind::Hashes))
    }

    #[getter]
    fn symbols(&self) -> Option<Vec<Option<String>>> {
        let meta = self.meta.as_ref()?;
        let n = self.index.len();
        Some((0..n).map(|i| meta.symbol(i).map(str::to_owned)).collect())
    }

    #[getter]
    fn parent_symbols(&self) -> Option<Vec<Option<String>>> {
        let meta = self.meta.as_ref()?;
        let n = self.index.len();
        Some(
            (0..n)
                .map(|i| meta.parent_symbol(i).map(str::to_owned))
                .collect(),
        )
    }

    #[getter]
    fn heading_paths(&self) -> Option<Vec<Vec<String>>> {
        let meta = self.meta.as_ref()?;
        let n = self.index.len();
        Some(
            (0..n)
                .map(|i| {
                    meta.heading_path(i)
                        .into_iter()
                        .map(str::to_owned)
                        .collect()
                })
                .collect(),
        )
    }

    #[getter]
    fn table_headers(&self) -> Option<Vec<Option<String>>> {
        let meta = self.meta.as_ref()?;
        let n = self.index.len();
        Some(
            (0..n)
                .map(|i| meta.table_header(i).map(str::to_owned))
                .collect(),
        )
    }

    fn __len__(&self) -> usize {
        self.index.len()
    }

    /// Materializes chunk substrings directly from the original UTF-8 byte buffer
    /// into a Python list without intermediate Rust `String` allocations.
    fn extract_texts<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
        let len = data.len();
        let n = self.index.len();
        for i in 0..n {
            let s = self.index.starts[i] as usize;
            let e = self.index.ends[i] as usize;
            if s > e || e > len {
                return Err(PyValueError::new_err(format!(
                    "chunk offset {s}..{e} out of bounds for buffer of length {len}"
                )));
            }
            std::str::from_utf8(&data[s..e])
                .map_err(|err| PyValueError::new_err(format!("invalid UTF-8 slice: {err}")))?;
        }
        // SAFETY: Every slice `s..e` was just bounds- and UTF-8-validated above.
        unsafe {
            let list_ptr = ffi::PyList_New(n as isize);
            if list_ptr.is_null() {
                return Err(PyErr::fetch(py));
            }
            for i in 0..n {
                let s = self.index.starts[i] as usize;
                let e = self.index.ends[i] as usize;
                let text = std::str::from_utf8_unchecked(&data[s..e]);
                let item = PyString::new(py, text);
                ffi::PyList_SetItem(list_ptr, i as isize, item.into_ptr());
            }
            Ok(Bound::from_owned_ptr(py, list_ptr).downcast_into_unchecked::<PyList>())
        }
    }

    /// Materializes chunk byte slices directly into a Python `list[bytes]` without UTF-8 decoding.
    fn extract_bytes<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
        let len = data.len();
        for i in 0..self.index.len() {
            let s = self.index.starts[i] as usize;
            let e = self.index.ends[i] as usize;
            if s > e || e > len {
                return Err(PyValueError::new_err(format!(
                    "chunk offset {s}..{e} out of bounds for buffer of length {len}"
                )));
            }
        }
        build_py_bytes_list(py, data, &self.index)
    }
}

/// Per-file result returned by `chunk_files`.
#[pyclass(frozen)]
pub struct FileChunkResult {
    #[pyo3(get)]
    path: String,
    #[pyo3(get)]
    bytes: usize,
    index: Arc<ChunkIndex>,
    meta: Option<Arc<ChunkMeta>>,
}

#[pymethods]
impl FileChunkResult {
    #[getter]
    fn chunks(&self) -> ChunkResult {
        ChunkResult {
            index: Arc::clone(&self.index),
            meta: self.meta.as_ref().map(Arc::clone),
        }
    }
}

fn validate_config(max_tokens: u16, overlap: u16, min_tokens: u16) -> PyResult<ChunkConfig> {
    if max_tokens == 0 {
        return Err(PyValueError::new_err("max_tokens must be >= 1"));
    }
    if overlap >= max_tokens {
        return Err(PyValueError::new_err(format!(
            "overlap ({overlap}) must be strictly less than max_tokens ({max_tokens})"
        )));
    }
    Ok(ChunkConfig {
        max_tokens,
        overlap_tokens: overlap,
        min_chunk_tokens: min_tokens,
    })
}

fn extract_tokenizer_json_bytes(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u8>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(s) = val.extract::<String>() {
        return Ok(Some(s.into_bytes()));
    }
    if let Ok(b) = val.extract::<Vec<u8>>() {
        return Ok(Some(b));
    }
    Err(PyTypeError::new_err(
        "tokenizer_json must be str, bytes, or None",
    ))
}

fn build_sizer_with_hf(
    tokenizer: &str,
    tokenizer_path: Option<&str>,
    tokenizer_json: Option<&[u8]>,
) -> PyResult<Box<dyn TokenSizer>> {
    if tokenizer_path.is_some() && tokenizer_json.is_some() {
        return Err(PyValueError::new_err(
            "cannot specify both tokenizer_path and tokenizer_json",
        ));
    }
    if tokenizer_path.is_some() || tokenizer_json.is_some() {
        if tokenizer != "hf" && tokenizer != "heuristic" {
            return Err(PyValueError::new_err(format!(
                "tokenizer='{tokenizer}' cannot be combined with tokenizer_path or tokenizer_json"
            )));
        }
        #[cfg(feature = "hf-tokenizer")]
        {
            return if let Some(path) = tokenizer_path {
                rustchunk_token::hf::load_cached_hf_tokenizer_file(path)
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(PyValueError::new_err)
            } else {
                let bytes = tokenizer_json.expect("checked is_some");
                rustchunk_token::hf::load_cached_hf_tokenizer_bytes(bytes)
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(PyValueError::new_err)
            };
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            return Err(PyValueError::new_err(
                "tokenizer_path/tokenizer_json requires building rustchunk with the 'hf-tokenizer' feature",
            ));
        }
    }
    if tokenizer == "hf" {
        return Err(PyValueError::new_err(
            "tokenizer='hf' requires tokenizer_path or tokenizer_json",
        ));
    }
    build_sizer(tokenizer)
}

fn build_sizer(tokenizer: &str) -> PyResult<Box<dyn TokenSizer>> {
    match tokenizer {
        "heuristic" => Ok(Box::new(FastSimdEstimator::new())),
        "cl100k" => {
            #[cfg(feature = "bpe")]
            {
                rustchunk_token::bpe::ExactBpeSizer::cl100k()
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(PyValueError::new_err)
            }
            #[cfg(not(feature = "bpe"))]
            {
                Err(PyValueError::new_err(
                    "tokenizer 'cl100k' requires building rustchunk with the 'bpe' feature",
                ))
            }
        }
        "o200k" => {
            #[cfg(feature = "bpe")]
            {
                rustchunk_token::bpe::ExactBpeSizer::o200k()
                    .map(|s| Box::new(s) as Box<dyn TokenSizer>)
                    .map_err(PyValueError::new_err)
            }
            #[cfg(not(feature = "bpe"))]
            {
                Err(PyValueError::new_err(
                    "tokenizer 'o200k' requires building rustchunk with the 'bpe' feature",
                ))
            }
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported tokenizer: {other} (expected 'heuristic', 'cl100k', 'o200k', or 'hf')"
        ))),
    }
}

fn map_chunk_error(err: ChunkError) -> PyErr {
    match err {
        ChunkError::Io(IoError::Io(io_err)) => PyErr::from(io_err),
        ChunkError::InputTooLarge { .. } => PyValueError::new_err(err.to_string()),
    }
}

fn run_chunk(
    bytes: &[u8],
    config: ChunkConfig,
    mode: &str,
    sizer: &dyn TokenSizer,
) -> PyResult<ChunkIndex> {
    rustchunk_core::validate_input_len(bytes.len()).map_err(map_chunk_error)?;
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();

    match mode {
        "text" => {
            let sp = TextSplitter::new(false, config);
            chunk_large_slice_parallel(bytes, &sp, sizer, &config, &mut merged)
                .map_err(map_chunk_error)?;
        }
        "markdown" => {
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
                return Err(PyValueError::new_err(format!("unsupported mode: {other}")));
            }
        }
    }

    Ok(merged)
}

fn run_chunk_with_metadata(
    bytes: &[u8],
    config: ChunkConfig,
    mode: &str,
    sizer: &dyn TokenSizer,
) -> PyResult<(ChunkIndex, ChunkMeta)> {
    rustchunk_core::validate_input_len(bytes.len()).map_err(map_chunk_error)?;
    match mode {
        "text" => {
            let sp = TextSplitter::new(false, config);
            chunk_large_slice_parallel_with_metadata(bytes, &sp, sizer, &config)
                .map_err(map_chunk_error)
        }
        "markdown" => {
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
                Err(PyValueError::new_err(format!("unsupported mode: {other}")))
            }
        }
    }
}

/// Zero-copy offset API: returns a `ChunkResult` exposing read-only Buffer Protocol views
/// (`starts`, `ends`, `token_lens`, `kinds`) usable with `memoryview` and `np.asarray`.
/// When `include_metadata=True`, also populates `line_starts`, `line_ends`, `symbols`,
/// `parent_symbols`, and `heading_paths`.
#[pyfunction]
#[pyo3(signature = (data, max_tokens=512, overlap=0, min_tokens=32, mode="markdown", tokenizer="heuristic", include_metadata=false, tokenizer_path=None, tokenizer_json=None))]
#[allow(clippy::too_many_arguments)]
fn chunk_offsets(
    py: Python<'_>,
    data: &[u8],
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
    mode: &str,
    tokenizer: &str,
    include_metadata: bool,
    tokenizer_path: Option<&str>,
    tokenizer_json: Option<&Bound<'_, PyAny>>,
) -> PyResult<ChunkResult> {
    let cfg = validate_config(max_tokens, overlap, min_tokens)?;
    let tok_bytes = extract_tokenizer_json_bytes(tokenizer_json)?;
    let sizer = build_sizer_with_hf(tokenizer, tokenizer_path, tok_bytes.as_deref())?;
    if include_metadata {
        let (idx, meta) =
            py.allow_threads(|| run_chunk_with_metadata(data, cfg, mode, sizer.as_ref()))?;
        Ok(ChunkResult::from_index_and_meta(idx, meta))
    } else {
        let idx = py.allow_threads(|| run_chunk(data, cfg, mode, sizer.as_ref()))?;
        Ok(ChunkResult::from_index(idx))
    }
}

/// Drop-in compatibility API returning Python strings for each chunk.
/// Constructs the Python list directly via `PyList_New` + `PyList_SET_ITEM`.
#[pyfunction]
#[pyo3(signature = (text, max_tokens=512, overlap=0, min_tokens=32, mode="markdown", tokenizer="heuristic", tokenizer_path=None, tokenizer_json=None))]
#[allow(clippy::too_many_arguments)]
fn chunk_text<'py>(
    py: Python<'py>,
    text: &str,
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
    mode: &str,
    tokenizer: &str,
    tokenizer_path: Option<&str>,
    tokenizer_json: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let cfg = validate_config(max_tokens, overlap, min_tokens)?;
    let tok_bytes = extract_tokenizer_json_bytes(tokenizer_json)?;
    let sizer = build_sizer_with_hf(tokenizer, tokenizer_path, tok_bytes.as_deref())?;
    let bytes = text.as_bytes();
    let idx = py.allow_threads(|| run_chunk(bytes, cfg, mode, sizer.as_ref()))?;
    if mode == "markdown" && idx.kinds.contains(&(ChunkKind::Table as u8)) {
        let mut meta = ChunkMeta::new();
        compute_markdown_table_headers(bytes, &idx, &mut meta);
        let n = idx.len();
        // SAFETY: same PyList_New + PyList_SetItem ownership transfer as `build_py_str_list`.
        unsafe {
            let list_ptr = ffi::PyList_New(n as isize);
            if list_ptr.is_null() {
                return Err(PyErr::fetch(py));
            }
            for i in 0..n {
                let s = materialize_chunk_text(bytes, &idx, Some(&meta), i);
                let item = PyString::new(py, s.as_ref());
                ffi::PyList_SetItem(list_ptr, i as isize, item.into_ptr());
            }
            return Ok(Bound::from_owned_ptr(py, list_ptr).downcast_into_unchecked::<PyList>());
        }
    }
    build_py_str_list(py, text, &idx)
}

/// Fast chunking API returning Python `bytes` objects for each chunk (avoids UTF-8 -> UCS-2/4 decoding).
#[pyfunction]
#[pyo3(signature = (data, max_tokens=512, overlap=0, min_tokens=32, mode="markdown", tokenizer="heuristic", tokenizer_path=None, tokenizer_json=None))]
#[allow(clippy::too_many_arguments)]
fn chunk_text_bytes<'py>(
    py: Python<'py>,
    data: &[u8],
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
    mode: &str,
    tokenizer: &str,
    tokenizer_path: Option<&str>,
    tokenizer_json: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let cfg = validate_config(max_tokens, overlap, min_tokens)?;
    let tok_bytes = extract_tokenizer_json_bytes(tokenizer_json)?;
    let sizer = build_sizer_with_hf(tokenizer, tokenizer_path, tok_bytes.as_deref())?;
    let idx = py.allow_threads(|| run_chunk(data, cfg, mode, sizer.as_ref()))?;
    build_py_bytes_list(py, data, &idx)
}

/// Batch-first parallel file chunking with GIL released across all Rayon workers.
/// Returns a `FileChunkResult` per input path containing zero-copy chunk offsets.
/// When `include_metadata=True`, also populates line numbers, heading breadcrumbs, and AST symbols.
#[pyfunction]
#[pyo3(signature = (paths, max_tokens=512, overlap=0, min_tokens=32, tokenizer="heuristic", include_metadata=false, tokenizer_path=None, tokenizer_json=None))]
#[allow(clippy::too_many_arguments)]
fn chunk_files(
    py: Python<'_>,
    paths: Vec<String>,
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
    tokenizer: &str,
    include_metadata: bool,
    tokenizer_path: Option<&str>,
    tokenizer_json: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<FileChunkResult>> {
    let cfg = validate_config(max_tokens, overlap, min_tokens)?;
    let tok_bytes = extract_tokenizer_json_bytes(tokenizer_json)?;
    let sizer = build_sizer_with_hf(tokenizer, tokenizer_path, tok_bytes.as_deref())?;
    let pb: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();

    if include_metadata {
        let results: Vec<Result<(PathBuf, usize, ChunkIndex, ChunkMeta), ChunkError>> = py
            .allow_threads(|| {
                pb.par_iter()
                    .map_init(
                        || ReusableBuffer::with_capacity(MMAP_THRESHOLD as usize),
                        |buf, path| {
                            let view = load_file(path, buf)?;
                            let bytes = view.len();
                            let (idx, meta) =
                                if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                                    if let Some(lang) = AstLanguage::from_extension(ext) {
                                        AstSplitter::new(lang, cfg).split_with_metadata(
                                            &view,
                                            &cfg,
                                            sizer.as_ref(),
                                        )?
                                    } else if ext.eq_ignore_ascii_case("md")
                                        || ext.eq_ignore_ascii_case("markdown")
                                    {
                                        TextSplitter::new(true, cfg)
                                            .split_with_metadata(&view, sizer.as_ref())?
                                    } else if ext.eq_ignore_ascii_case("html")
                                        || ext.eq_ignore_ascii_case("htm")
                                    {
                                        HtmlSplitter::new(cfg)
                                            .split_with_metadata(&view, sizer.as_ref())?
                                    } else if ext.eq_ignore_ascii_case("json") {
                                        JsonSplitter::new(cfg)
                                            .split_with_metadata(&view, sizer.as_ref())?
                                    } else {
                                        TextSplitter::new(false, cfg)
                                            .split_with_metadata(&view, sizer.as_ref())?
                                    }
                                } else {
                                    TextSplitter::new(false, cfg)
                                        .split_with_metadata(&view, sizer.as_ref())?
                                };
                            Ok((path.clone(), bytes, idx, meta))
                        },
                    )
                    .collect()
            });

        let mut out = Vec::with_capacity(results.len());
        for r in results {
            let (path, bytes, idx, meta) = r.map_err(map_chunk_error)?;
            out.push(FileChunkResult {
                path: path.to_string_lossy().into_owned(),
                bytes,
                index: Arc::new(idx),
                meta: Some(Arc::new(meta)),
            });
        }
        return Ok(out);
    }

    let results = py.allow_threads(|| {
        chunk_files_parallel(&pb, sizer.as_ref(), &cfg, true, |path: &Path| {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return Box::new(AstSplitter::new(lang, cfg));
                }
                if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
                    return Box::new(TextSplitter::new(true, cfg));
                }
                if ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm") {
                    return Box::new(HtmlSplitter::new(cfg));
                }
                if ext.eq_ignore_ascii_case("json") {
                    return Box::new(JsonSplitter::new(cfg));
                }
            }
            Box::new(TextSplitter::new(false, cfg))
        })
    });

    let mut out = Vec::with_capacity(results.len());
    for r in results {
        let info = r.map_err(map_chunk_error)?;
        let index = info.index.unwrap_or_default();
        out.push(FileChunkResult {
            path: info.path.to_string_lossy().into_owned(),
            bytes: info.bytes,
            index: Arc::new(index),
            meta: None,
        });
    }
    Ok(out)
}

/// Zero-copy incremental diff result exposing read-only `uint32` PEP 3118 views.
#[pyclass(frozen)]
pub struct ChunkDiffResult {
    diff: Arc<ChunkDiff>,
}

#[pymethods]
impl ChunkDiffResult {
    #[getter]
    fn added(&self) -> BufferView {
        BufferView::from_diff(Arc::clone(&self.diff), ArrayKind::DiffAdded)
    }

    #[getter]
    fn removed(&self) -> BufferView {
        BufferView::from_diff(Arc::clone(&self.diff), ArrayKind::DiffRemoved)
    }

    #[getter]
    fn unchanged_old(&self) -> BufferView {
        BufferView::from_diff(Arc::clone(&self.diff), ArrayKind::DiffUnchangedOld)
    }

    #[getter]
    fn unchanged_new(&self) -> BufferView {
        BufferView::from_diff(Arc::clone(&self.diff), ArrayKind::DiffUnchangedNew)
    }
}

fn extract_u64_hashes(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(buf) = PyBuffer::<u64>::get(obj) {
        if let Some(slice) = buf.as_slice(py) {
            return Ok(slice.iter().map(|cell| cell.get()).collect());
        }
        return buf.to_vec(py);
    }
    obj.extract::<Vec<u64>>()
}

/// Computes an incremental multiset diff between two `uint64` hash sequences
/// (accepts `BufferView`, `memoryview`, `numpy.ndarray`, or `Sequence[int]`).
#[pyfunction]
fn diff_chunks(
    py: Python<'_>,
    old_hashes: &Bound<'_, PyAny>,
    new_hashes: &Bound<'_, PyAny>,
) -> PyResult<ChunkDiffResult> {
    let old_vec = extract_u64_hashes(py, old_hashes)?;
    let new_vec = extract_u64_hashes(py, new_hashes)?;
    let diff = py.allow_threads(|| core_diff_chunks(&old_vec, &new_vec));
    Ok(ChunkDiffResult {
        diff: Arc::new(diff),
    })
}

#[pymodule]
fn rustchunk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BufferView>()?;
    m.add_class::<ChunkResult>()?;
    m.add_class::<ChunkDiffResult>()?;
    m.add_class::<FileChunkResult>()?;
    m.add_function(wrap_pyfunction!(chunk_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_text, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_text_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_files, m)?)?;
    m.add_function(wrap_pyfunction!(diff_chunks, m)?)?;
    Ok(())
}
