use std::path::{Path, PathBuf};

use fastchunk_ast::{AstLanguage, AstSplitter};
use fastchunk_core::merge::merge_spans;
use fastchunk_core::parallel::{chunk_files_parallel, chunk_large_slice_parallel};
use fastchunk_core::text::TextSplitter;
use fastchunk_core::{ChunkConfig, ChunkIndex, Splitter};
use fastchunk_token::FastSimdEstimator;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn run_chunk(bytes: &[u8], config: ChunkConfig, mode: &str) -> PyResult<ChunkIndex> {
    fastchunk_core::validate_input_len(bytes.len())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let sizer = FastSimdEstimator::new();
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();

    match mode {
        "text" => {
            let sp = TextSplitter::new(false, config);
            chunk_large_slice_parallel(bytes, &sp, &sizer, &config, &mut merged)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        "markdown" => {
            let sp = TextSplitter::new(true, config);
            chunk_large_slice_parallel(bytes, &sp, &sizer, &config, &mut merged)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        "python" | "py" => {
            AstSplitter::new(AstLanguage::Python, config).split_into(bytes, &sizer, &mut raw);
            merge_spans(&raw, &config, &mut merged);
        }
        "ts" | "typescript" => {
            AstSplitter::new(AstLanguage::TypeScript, config).split_into(bytes, &sizer, &mut raw);
            merge_spans(&raw, &config, &mut merged);
        }
        "tsx" => {
            AstSplitter::new(AstLanguage::Tsx, config).split_into(bytes, &sizer, &mut raw);
            merge_spans(&raw, &config, &mut merged);
        }
        "rust" | "rs" => {
            AstSplitter::new(AstLanguage::Rust, config).split_into(bytes, &sizer, &mut raw);
            merge_spans(&raw, &config, &mut merged);
        }
        "go" => {
            AstSplitter::new(AstLanguage::Go, config).split_into(bytes, &sizer, &mut raw);
            merge_spans(&raw, &config, &mut merged);
        }
        other => {
            return Err(PyValueError::new_err(format!("unsupported mode: {other}")));
        }
    }

    Ok(merged)
}

#[inline]
fn u32_vec_to_le_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Zero-copy offset API: returns packed little-endian `uint32` `(starts, ends)` buffers.
/// Wrap with `np.frombuffer(starts, dtype=np.uint32)` without constructing Python strings.
#[pyfunction]
#[pyo3(signature = (data, max_tokens=512, overlap=0, min_tokens=32, mode="markdown"))]
fn chunk_offsets<'py>(
    py: Python<'py>,
    data: &[u8],
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
    mode: &str,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let cfg = ChunkConfig {
        max_tokens,
        overlap_tokens: overlap,
        min_chunk_tokens: min_tokens,
    };
    let idx = py.allow_threads(|| run_chunk(data, cfg, mode))?;
    let starts_bytes = u32_vec_to_le_bytes(&idx.starts);
    let ends_bytes = u32_vec_to_le_bytes(&idx.ends);
    Ok((
        PyBytes::new(py, &starts_bytes),
        PyBytes::new(py, &ends_bytes),
    ))
}

/// Drop-in compatibility API returning Python strings for each chunk.
#[pyfunction]
#[pyo3(signature = (text, max_tokens=512, overlap=0, min_tokens=32, mode="markdown"))]
fn chunk_text(
    py: Python<'_>,
    text: &str,
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
    mode: &str,
) -> PyResult<Vec<String>> {
    let cfg = ChunkConfig {
        max_tokens,
        overlap_tokens: overlap,
        min_chunk_tokens: min_tokens,
    };
    let bytes = text.as_bytes();
    let idx = py.allow_threads(|| run_chunk(bytes, cfg, mode))?;
    let mut chunks = Vec::with_capacity(idx.len());
    for i in 0..idx.len() {
        let s = idx.starts[i] as usize;
        let e = idx.ends[i] as usize;
        chunks.push(text[s..e].to_owned());
    }
    Ok(chunks)
}

/// Batch-first parallel file chunking with GIL released across all Rayon workers.
#[pyfunction]
#[pyo3(signature = (paths, max_tokens=512, overlap=0, min_tokens=32))]
fn chunk_files(
    py: Python<'_>,
    paths: Vec<String>,
    max_tokens: u16,
    overlap: u16,
    min_tokens: u16,
) -> PyResult<Vec<(usize, usize)>> {
    let cfg = ChunkConfig {
        max_tokens,
        overlap_tokens: overlap,
        min_chunk_tokens: min_tokens,
    };
    let pb: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let sizer = FastSimdEstimator::new();

    let results = py.allow_threads(|| {
        chunk_files_parallel(&pb, &sizer, &cfg, false, |path: &Path| {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if let Some(lang) = AstLanguage::from_extension(ext) {
                    return Box::new(AstSplitter::new(lang, cfg));
                }
                if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown") {
                    return Box::new(TextSplitter::new(true, cfg));
                }
            }
            Box::new(TextSplitter::new(false, cfg))
        })
    });

    let mut summary = Vec::with_capacity(results.len());
    for r in results {
        let info = r.map_err(|e| PyValueError::new_err(e.to_string()))?;
        summary.push((info.bytes, info.chunks));
    }
    Ok(summary)
}

#[pymodule]
fn fastchunk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(chunk_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_text, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_files, m)?)?;
    Ok(())
}
