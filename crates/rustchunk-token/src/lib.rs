//! Token sizing backends for `rustchunk`.
//!
//! - [`FastSimdEstimator`]: runtime-dispatched AVX2 (`x86_64`), NEON (`aarch64`), and
//!   branchless 64-bit SWAR heuristic estimator with scalar parity.
//! - `bpe::ExactBpeSizer` (behind the `bpe` feature): `OnceLock`-cached `cl100k_base`
//!   and `o200k_base` tokenizers with single-pass [`rustchunk_core::PreparedSizer`] support.
//!
//! # Example
//!
//! ```
//! use rustchunk_core::TokenSizer;
//! use rustchunk_token::FastSimdEstimator;
//!
//! let est = FastSimdEstimator::new();
//! assert_eq!(est.count_tokens(b""), 0);
//! assert!(est.count_tokens(b"hello world") >= 2);
//! ```

use rustchunk_core::TokenSizer;

#[cfg(feature = "hf-tokenizer")]
pub mod hf;
#[cfg(feature = "hf-tokenizer")]
pub use hf::HfTokenizerSizer;

/// Ultra-fast zero-allocation token estimator operating directly on raw UTF-8 bytes.
///
/// Uses a unified deterministic bitmask heuristic across all backends (AVX2, NEON, SWAR, scalar)
/// so every architecture produces identical `u16` counts for any byte slice:
/// - `is_utf8_lead`: `(b & 0xC0) == 0xC0`
/// - `is_ascii_alnum`: `0-9`, `A-Z`, `a-z`, `_`
/// - `is_ascii_punct`: `0x21..=0x7E` and not `is_ascii_alnum`
/// - `alnum_word_starts`: `alnum_mask & !((alnum_mask << 1) | prev_ended_alnum)`
/// - `word_tokens = (alnum_bytes + 3 * alnum_word_starts) / 4`
/// - `tokens = word_tokens + punct_bytes + utf8_lead_bytes.div_ceil(2)` (saturated to `u16::MAX`)
#[derive(Copy, Clone, Debug, Default)]
pub struct FastSimdEstimator;

impl FastSimdEstimator {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

#[inline]
fn finalize_counts(alnum: u64, word_starts: u64, punct: u64, utf8_lead: u64) -> u16 {
    let word_tokens = alnum.saturating_add(word_starts.saturating_mul(3)) / 4;
    let total = word_tokens
        .saturating_add(punct)
        .saturating_add(utf8_lead.div_ceil(2));
    total.min(u16::MAX as u64) as u16
}

#[inline]
fn scalar_accum(slice: &[u8], mut prev_ended_alnum: bool) -> (u64, u64, u64, u64) {
    let mut alnum = 0u64;
    let mut word_starts = 0u64;
    let mut punct = 0u64;
    let mut utf8_lead = 0u64;

    for &b in slice {
        let is_alnum = b.is_ascii_alphanumeric() || b == b'_';
        if is_alnum {
            alnum += 1;
            if !prev_ended_alnum {
                word_starts += 1;
            }
        } else if (0x21..=0x7E).contains(&b) {
            punct += 1;
        } else if (b & 0xC0) == 0xC0 {
            utf8_lead += 1;
        }
        prev_ended_alnum = is_alnum;
    }

    (alnum, word_starts, punct, utf8_lead)
}

/// Scalar reference token estimator.
#[inline]
pub fn count_tokens_scalar(slice: &[u8]) -> u16 {
    let (alnum, word_starts, punct, utf8_lead) = scalar_accum(slice, false);
    finalize_counts(alnum, word_starts, punct, utf8_lead)
}

/// Branchless 64-bit SWAR token estimator (8 bytes per iteration).
#[inline]
pub fn count_tokens_swar(slice: &[u8]) -> u16 {
    const H: u64 = 0x8080_8080_8080_8080;
    const L: u64 = 0x0101_0101_0101_0101;
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const CASE_BIT: u64 = 0x2020_2020_2020_2020;
    const UNDERSCORE: u64 = 0x5F5F_5F5F_5F5F_5F5F;

    let mut alnum = 0u64;
    let mut word_starts = 0u64;
    let mut punct = 0u64;
    let mut utf8_lead = 0u64;
    let mut prev_ended_alnum = 0u64; // 0x80 if previous byte was alnum, else 0

    let chunks = slice.chunks_exact(8);
    let rem = chunks.remainder();

    for chunk in chunks {
        let w = u64::from_le_bytes(chunk.try_into().expect("chunks_exact(8)"));
        let not_high = (!w) & H;
        let masked = w & LOW7;

        // Printable ASCII: 0x21..=0x7E
        let ge_21 = masked.wrapping_add(L * (128 - 0x21));
        let gt_7e = masked.wrapping_add(L);
        let printable_mask = ge_21 & !gt_7e & not_high;

        // Digits: 0x30..=0x39
        let ge_30 = masked.wrapping_add(L * (128 - 0x30));
        let gt_39 = masked.wrapping_add(L * (127 - 0x39));
        let digit_mask = ge_30 & !gt_39 & not_high;

        // ASCII letters (fold uppercase A-Z onto a-z via | 0x20): 0x61..=0x7A
        let lower = masked | CASE_BIT;
        let ge_61 = lower.wrapping_add(L * (128 - 0x61));
        let gt_7a = lower.wrapping_add(L * (127 - 0x7A));
        let alpha_mask = ge_61 & !gt_7a & not_high;

        // Underscore: 0x5F (carry-free equality check)
        let diff = masked ^ UNDERSCORE;
        let underscore_mask = !diff.wrapping_add(LOW7) & not_high;

        let alnum_mask = digit_mask | alpha_mask | underscore_mask;
        let punct_mask = printable_mask & !alnum_mask;
        let utf8_mask = w & (w << 1) & H;

        // Flag sits in bit 7 of each byte lane; shifting left by 8 propagates lane i -> i+1.
        let starts_mask = alnum_mask & !((alnum_mask << 8) | prev_ended_alnum);
        prev_ended_alnum = alnum_mask >> 56;

        alnum += alnum_mask.count_ones() as u64;
        word_starts += starts_mask.count_ones() as u64;
        punct += punct_mask.count_ones() as u64;
        utf8_lead += utf8_mask.count_ones() as u64;
    }

    let (t_alnum, t_starts, t_punct, t_utf8) = scalar_accum(rem, prev_ended_alnum != 0);
    finalize_counts(
        alnum + t_alnum,
        word_starts + t_starts,
        punct + t_punct,
        utf8_lead + t_utf8,
    )
}

/// Runtime-dispatched AVX2 token estimator (32 bytes per iteration).
///
/// # Safety
/// The caller must ensure that the executing CPU supports AVX2 instructions
/// (e.g., via `std::arch::is_x86_feature_detected!("avx2")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn count_tokens_avx2(slice: &[u8]) -> u16 {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8,
        _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8,
    };

    let mut alnum = 0u64;
    let mut word_starts = 0u64;
    let mut punct = 0u64;
    let mut utf8_lead = 0u64;
    let mut prev_ended_alnum = 0u32;

    let c0 = _mm256_set1_epi8(0xC0u8 as i8);
    let lo_print = _mm256_set1_epi8(0x20);
    let hi_print = _mm256_set1_epi8(0x7F);
    let lo_digit = _mm256_set1_epi8(0x2F);
    let hi_digit = _mm256_set1_epi8(0x3A);
    let case_bit = _mm256_set1_epi8(0x20);
    let lo_alpha = _mm256_set1_epi8(0x60);
    let hi_alpha = _mm256_set1_epi8(0x7B);
    let underscore = _mm256_set1_epi8(b'_' as i8);

    let chunks = slice.chunks_exact(32);
    let rem = chunks.remainder();

    for chunk in chunks {
        // SAFETY: `chunks_exact(32)` guarantees `chunk` has exactly 32 readable bytes.
        // `_mm256_loadu_si256` supports arbitrary alignment.
        let v = _mm256_loadu_si256(chunk.as_ptr() as *const __m256i);

        // Non-ASCII bytes are negative in signed i8, so they never satisfy > positive.
        let is_print = _mm256_and_si256(
            _mm256_cmpgt_epi8(v, lo_print),
            _mm256_cmpgt_epi8(hi_print, v),
        );
        let is_digit = _mm256_and_si256(
            _mm256_cmpgt_epi8(v, lo_digit),
            _mm256_cmpgt_epi8(hi_digit, v),
        );
        let lower = _mm256_or_si256(v, case_bit);
        let is_alpha = _mm256_and_si256(
            _mm256_cmpgt_epi8(lower, lo_alpha),
            _mm256_cmpgt_epi8(hi_alpha, lower),
        );
        let is_under = _mm256_cmpeq_epi8(v, underscore);

        let is_alnum = _mm256_or_si256(_mm256_or_si256(is_digit, is_alpha), is_under);
        let is_punct = _mm256_andnot_si256(is_alnum, is_print);
        let is_utf8 = _mm256_cmpeq_epi8(_mm256_and_si256(v, c0), c0);

        let alnum_mask = _mm256_movemask_epi8(is_alnum) as u32;
        let punct_mask = _mm256_movemask_epi8(is_punct) as u32;
        let utf8_mask = _mm256_movemask_epi8(is_utf8) as u32;

        let starts_mask = alnum_mask & !((alnum_mask << 1) | prev_ended_alnum);
        prev_ended_alnum = alnum_mask >> 31;

        alnum += alnum_mask.count_ones() as u64;
        word_starts += starts_mask.count_ones() as u64;
        punct += punct_mask.count_ones() as u64;
        utf8_lead += utf8_mask.count_ones() as u64;
    }

    let (t_alnum, t_starts, t_punct, t_utf8) = scalar_accum(rem, prev_ended_alnum != 0);
    finalize_counts(
        alnum + t_alnum,
        word_starts + t_starts,
        punct + t_punct,
        utf8_lead + t_utf8,
    )
}

/// NEON token estimator (16 bytes per iteration).
#[cfg(target_arch = "aarch64")]
pub fn count_tokens_neon(slice: &[u8]) -> u16 {
    use std::arch::aarch64::{
        uint8x16_t, vaddv_u8, vandq_u8, vbicq_u8, vceqq_u8, vcgeq_u8, vcleq_u8, vdupq_n_u8,
        vget_high_u8, vget_low_u8, vld1q_u8, vorrq_u8,
    };

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    #[inline]
    unsafe fn movemask(mask: uint8x16_t, weights: uint8x16_t) -> u16 {
        let weighted = vandq_u8(mask, weights);
        let lo = vaddv_u8(vget_low_u8(weighted)) as u16;
        let hi = vaddv_u8(vget_high_u8(weighted)) as u16;
        lo | (hi << 8)
    }

    let mut alnum = 0u64;
    let mut word_starts = 0u64;
    let mut punct = 0u64;
    let mut utf8_lead = 0u64;
    let mut prev_ended_alnum = 0u16;

    let chunks = slice.chunks_exact(16);
    let rem = chunks.remainder();

    // SAFETY: NEON is always available on aarch64. `BIT_WEIGHTS` has exactly 16 bytes.
    unsafe {
        let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
        let c0 = vdupq_n_u8(0xC0);
        let lo_print = vdupq_n_u8(0x21);
        let hi_print = vdupq_n_u8(0x7E);
        let lo_digit = vdupq_n_u8(b'0');
        let hi_digit = vdupq_n_u8(b'9');
        let case_bit = vdupq_n_u8(0x20);
        let lo_alpha = vdupq_n_u8(b'a');
        let hi_alpha = vdupq_n_u8(b'z');
        let underscore = vdupq_n_u8(b'_');

        for chunk in chunks {
            // SAFETY: `chunks_exact(16)` guarantees `chunk` has exactly 16 readable bytes.
            let v = vld1q_u8(chunk.as_ptr());

            let is_print = vandq_u8(vcgeq_u8(v, lo_print), vcleq_u8(v, hi_print));
            let is_digit = vandq_u8(vcgeq_u8(v, lo_digit), vcleq_u8(v, hi_digit));
            let lower = vorrq_u8(v, case_bit);
            let is_alpha = vandq_u8(vcgeq_u8(lower, lo_alpha), vcleq_u8(lower, hi_alpha));
            let is_under = vceqq_u8(v, underscore);

            let is_alnum = vorrq_u8(vorrq_u8(is_digit, is_alpha), is_under);
            let is_punct = vbicq_u8(is_print, is_alnum);
            let is_utf8 = vceqq_u8(vandq_u8(v, c0), c0);

            let alnum_mask = movemask(is_alnum, weights);
            let punct_mask = movemask(is_punct, weights);
            let utf8_mask = movemask(is_utf8, weights);

            let starts_mask = alnum_mask & !((alnum_mask << 1) | prev_ended_alnum);
            prev_ended_alnum = alnum_mask >> 15;

            alnum += alnum_mask.count_ones() as u64;
            word_starts += starts_mask.count_ones() as u64;
            punct += punct_mask.count_ones() as u64;
            utf8_lead += utf8_mask.count_ones() as u64;
        }
    }

    let (t_alnum, t_starts, t_punct, t_utf8) = scalar_accum(rem, prev_ended_alnum != 0);
    finalize_counts(
        alnum + t_alnum,
        word_starts + t_starts,
        punct + t_punct,
        utf8_lead + t_utf8,
    )
}

impl TokenSizer for FastSimdEstimator {
    #[inline]
    fn count_tokens(&self, slice: &[u8]) -> u16 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability was just verified at runtime.
                return unsafe { count_tokens_avx2(slice) };
            }
            count_tokens_swar(slice)
        }

        #[cfg(target_arch = "aarch64")]
        {
            count_tokens_neon(slice)
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            count_tokens_swar(slice)
        }
    }
}

#[cfg(feature = "bpe")]
pub mod bpe {
    use std::borrow::Cow;
    use std::sync::OnceLock;

    use rustchunk_core::TokenSizer;
    use tiktoken_rs::{cl100k_base, o200k_base, CoreBPE};

    static CL100K: OnceLock<Result<CoreBPE, String>> = OnceLock::new();
    static O200K: OnceLock<Result<CoreBPE, String>> = OnceLock::new();

    /// Exact BPE token counter backed by `tiktoken-rs`.
    /// Intended to be called once per atomic span (prefix-sum friendly), never inside merge loops.
    ///
    /// Vocabulary instances are cached globally via `OnceLock` so repeated construction
    /// never reloads vocabulary files.
    pub struct ExactBpeSizer {
        bpe: &'static CoreBPE,
    }

    impl ExactBpeSizer {
        pub fn cl100k() -> Result<Self, String> {
            let res = CL100K.get_or_init(|| cl100k_base().map_err(|e| e.to_string()));
            match res {
                Ok(bpe) => Ok(Self { bpe }),
                Err(e) => Err(e.clone()),
            }
        }

        pub fn o200k() -> Result<Self, String> {
            let res = O200K.get_or_init(|| o200k_base().map_err(|e| e.to_string()));
            match res {
                Ok(bpe) => Ok(Self { bpe }),
                Err(e) => Err(e.clone()),
            }
        }
    }

    impl TokenSizer for ExactBpeSizer {
        #[inline]
        fn count_tokens(&self, slice: &[u8]) -> u16 {
            if slice.is_empty() {
                return 0;
            }
            let text: Cow<'_, str> = match std::str::from_utf8(slice) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => String::from_utf8_lossy(slice),
            };
            self.bpe
                .encode_with_special_tokens(&text)
                .len()
                .min(u16::MAX as usize) as u16
        }

        fn prepare_prefix_offsets(&self, input: &[u8]) -> Option<Vec<u32>> {
            if input.is_empty() {
                return Some(Vec::new());
            }
            if input.len() > u32::MAX as usize {
                return None;
            }
            let text = std::str::from_utf8(input).ok()?;
            let tokens = self.bpe.encode_with_special_tokens(text);
            let mut ends = Vec::with_capacity(tokens.len());
            let mut pos: u32 = 0;
            for bytes in self.bpe._decode_native_and_split(tokens) {
                pos = pos.saturating_add(bytes.len() as u32);
                ends.push(pos);
            }
            Some(ends)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimator_ascii_and_persian() {
        let est = FastSimdEstimator::new();
        assert_eq!(est.count_tokens(b""), 0);
        assert!(est.count_tokens(b"hello world") >= 2);
        assert!(est.count_tokens("سلام دنیا".as_bytes()) >= 2);
        assert!(est.count_tokens(b"fn main() { println!(\"hi\"); }") >= 5);
    }

    #[cfg(feature = "bpe")]
    #[test]
    fn exact_bpe_cl100k_and_o200k() {
        use bpe::ExactBpeSizer;

        let cl_a = ExactBpeSizer::cl100k().expect("cl100k init");
        let cl_b = ExactBpeSizer::cl100k().expect("cl100k cached");
        let o2_a = ExactBpeSizer::o200k().expect("o200k init");
        let o2_b = ExactBpeSizer::o200k().expect("o200k cached");

        for sizer in [&cl_a, &cl_b, &o2_a, &o2_b] {
            assert_eq!(sizer.count_tokens(b""), 0);
            assert!(sizer.count_tokens(b"Hello, world!") >= 2);
            assert!(sizer.count_tokens("سلام دنیا، تست توکن‌ساز".as_bytes()) >= 2);
            assert!(sizer.count_tokens(b"pub fn add(a: i32, b: i32) -> i32 { a + b }") >= 5);
            // Invalid UTF-8 must fall back to lossy decoding, never silently return 0.
            assert!(sizer.count_tokens(b"hello \xff\xfe world") >= 2);
        }

        // Exact cached parity check.
        assert_eq!(
            cl_a.count_tokens(b"rustchunk BPE caching"),
            cl_b.count_tokens(b"rustchunk BPE caching")
        );
        assert_eq!(
            o2_a.count_tokens(b"rustchunk BPE caching"),
            o2_b.count_tokens(b"rustchunk BPE caching")
        );

        // Single-pass PreparedSizer prefix-offset parity.
        let sample = "pub fn greet() -> &'static str { \"سلام دنیا hello\" }\n";
        let bytes = sample.as_bytes();
        let prep_cl = rustchunk_core::PreparedSizer::new(&cl_a, bytes);
        assert_eq!(
            prep_cl.count_range(bytes, 0, bytes.len()),
            cl_a.count_tokens(bytes)
        );
        assert!(prep_cl.count_range(bytes, 0, 15) > 0);
        assert_eq!(prep_cl.count_range(bytes, 10, 10), 0);

        let prep_o2 = rustchunk_core::PreparedSizer::new(&o2_a, bytes);
        assert_eq!(
            prep_o2.count_range(bytes, 0, bytes.len()),
            o2_a.count_tokens(bytes)
        );
    }
}
