use fastchunk_core::TokenSizer;
use fastchunk_token::{count_tokens_scalar, count_tokens_swar, FastSimdEstimator};
use proptest::prelude::*;

fn assert_all_backends_equal(slice: &[u8]) {
    let scalar = count_tokens_scalar(slice);
    let swar = count_tokens_swar(slice);
    let estimator = FastSimdEstimator::new().count_tokens(slice);

    assert_eq!(scalar, swar, "swar mismatch on len={}", slice.len());
    assert_eq!(
        scalar,
        estimator,
        "FastSimdEstimator mismatch on len={}",
        slice.len()
    );

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was just verified at runtime.
        let avx2 = unsafe { fastchunk_token::count_tokens_avx2(slice) };
        assert_eq!(scalar, avx2, "avx2 mismatch on len={}", slice.len());
    }

    #[cfg(target_arch = "aarch64")]
    {
        let neon = fastchunk_token::count_tokens_neon(slice);
        assert_eq!(scalar, neon, "neon mismatch on len={}", slice.len());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn random_bytes_all_backends_match(buf in prop::collection::vec(any::<u8>(), 0..=4096)) {
        assert_all_backends_equal(&buf);
    }

    #[test]
    fn unaligned_subslices_all_backends_match(
        buf in prop::collection::vec(any::<u8>(), 1..=4096),
        offset in 0usize..=63
    ) {
        let start = offset.min(buf.len());
        assert_all_backends_equal(&buf[start..]);
        if buf.len() > 1 {
            assert_all_backends_equal(&buf[1..]);
        }
    }

    #[test]
    fn ascii_word_boundary_stress(
        buf in prop::collection::vec(
            prop_oneof![
                b'a'..=b'z',
                b'A'..=b'Z',
                b'0'..=b'9',
                Just(b'_'),
                Just(b' '),
                Just(b'\n'),
                Just(b'.'),
                Just(b'-'),
                0xC0u8..=0xFFu8,
                0x80u8..=0xBFu8,
            ],
            0..=4096
        )
    ) {
        assert_all_backends_equal(&buf);
    }
}

#[test]
fn edge_cases_and_saturation() {
    assert_all_backends_equal(b"");
    assert_all_backends_equal(&[0x00, 0x1F, 0x20, 0x21, 0x7E, 0x7F, 0x80, 0xBF, 0xC0, 0xFF]);

    // All boundary ASCII bytes repeated across vector boundaries
    let mut boundary = Vec::new();
    for b in 0u8..=255u8 {
        boundary.push(b);
    }
    for offset in 0..33 {
        assert_all_backends_equal(&boundary[offset..]);
    }

    // Saturation check (> u16::MAX punctuation tokens)
    let huge = vec![b'!'; 70_000];
    assert_eq!(count_tokens_scalar(&huge), u16::MAX);
    assert_all_backends_equal(&huge);
}
