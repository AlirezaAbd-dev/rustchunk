use std::fs::File;
use std::io::Read;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;
use thiserror::Error;

/// Files up to 64 KiB are read directly into a reusable per-thread buffer to avoid
/// mmap page-fault and TLB shootdown overhead. Larger files are mmapped with sequential advice.
pub const MMAP_THRESHOLD: u64 = 64 * 1024;

#[derive(Error, Debug)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Reusable per-thread buffer for small-file reads.
#[derive(Debug, Default)]
pub struct ReusableBuffer {
    buf: Vec<u8>,
}

impl ReusableBuffer {
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Zero-copy view over file bytes: either borrowed from a reusable read buffer or memory-mapped.
pub enum InputView<'a> {
    Borrowed(&'a [u8]),
    Mapped(Mmap),
}

impl<'a> Deref for InputView<'a> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            InputView::Borrowed(slice) => slice,
            InputView::Mapped(mmap) => mmap.as_ref(),
        }
    }
}

/// Hybrid ingestion: direct `read` for small files (<= 64 KiB), `mmap` + `madvise` for larger files.
/// Empty files return an empty borrowed slice without calling `mmap` (which returns `EINVAL`).
pub fn load_file<'a>(path: &Path, buf: &'a mut ReusableBuffer) -> Result<InputView<'a>, IoError> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();

    if len == 0 {
        buf.buf.clear();
        return Ok(InputView::Borrowed(&buf.buf[..0]));
    }

    if len <= MMAP_THRESHOLD {
        buf.buf.clear();
        let cap = len as usize;
        if buf.buf.capacity() < cap {
            buf.buf.reserve(cap - buf.buf.capacity());
        }
        file.read_to_end(&mut buf.buf)?;
        Ok(InputView::Borrowed(&buf.buf))
    } else {
        // SAFETY: We treat the file as read-only for the lifetime of the Mmap.
        let mmap = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Sequential);
            let _ = mmap.advise(memmap2::Advice::WillNeed);
        }
        Ok(InputView::Mapped(mmap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn load_empty_file() {
        let f = NamedTempFile::new().unwrap();
        let mut buf = ReusableBuffer::with_capacity(64 * 1024);
        let view = load_file(f.path(), &mut buf).unwrap();
        assert!(view.is_empty());
        assert!(matches!(view, InputView::Borrowed(_)));
    }

    #[test]
    fn load_small_file_uses_buffer() {
        let mut f = NamedTempFile::new().unwrap();
        let payload = vec![b'a'; 4096];
        f.write_all(&payload).unwrap();
        f.flush().unwrap();

        let mut buf = ReusableBuffer::with_capacity(64 * 1024);
        let view = load_file(f.path(), &mut buf).unwrap();
        assert_eq!(&*view, &payload[..]);
        assert!(matches!(view, InputView::Borrowed(_)));
    }

    #[test]
    fn load_large_file_uses_mmap() {
        let mut f = NamedTempFile::new().unwrap();
        let payload = vec![b'z'; (MMAP_THRESHOLD as usize) + 1024];
        f.write_all(&payload).unwrap();
        f.flush().unwrap();

        let mut buf = ReusableBuffer::with_capacity(64 * 1024);
        let view = load_file(f.path(), &mut buf).unwrap();
        assert_eq!(&*view, &payload[..]);
        assert!(matches!(view, InputView::Mapped(_)));
    }
}
