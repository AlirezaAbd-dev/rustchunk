use proptest::prelude::*;
use rustchunk_core::merge::merge_spans;
use rustchunk_core::parallel::{
    chunk_large_slice_parallel, chunk_slice_parallel_with_threshold,
    chunk_slice_parallel_with_threshold_and_metadata, PARALLEL_SLICE_THRESHOLD,
};
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{ChunkConfig, ChunkIndex, Splitter, TokenSizer};

struct ByteDiv4;

impl TokenSizer for ByteDiv4 {
    fn count_tokens(&self, slice: &[u8]) -> u16 {
        slice.len().div_ceil(4).min(u16::MAX as usize) as u16
    }
}

fn arb_chunk_config() -> impl Strategy<Value = ChunkConfig> {
    (1u16..=256u16).prop_flat_map(|max_tokens| {
        let overlap = 0u16..max_tokens;
        let min_chunk = 0u16..=max_tokens;
        (Just(max_tokens), overlap, min_chunk).prop_map(
            |(max_tokens, overlap_tokens, min_chunk_tokens)| ChunkConfig {
                max_tokens,
                overlap_tokens,
                min_chunk_tokens,
            },
        )
    })
}

fn arb_markdown_text() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        Just("# Heading One\n".to_string()),
        Just("## عنوان فارسی\n".to_string()),
        Just("```rust\nfn main() { println!(\"ok\"); }\n```\n".to_string()),
        Just("~~~python\ndef f():\n    return 42\n~~~\n".to_string()),
        Just("سلام دنیا این یک متن فارسی با ایموجی 🚀 است.\n".to_string()),
        Just("\n".to_string()),
        Just("plain ascii line with words and spaces\n".to_string()),
        "\\PC{0,64}",
    ];
    proptest::collection::vec(piece, 0..24).prop_map(|parts| parts.concat())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn core_chunking_invariants(
        s in arb_markdown_text(),
        cfg in arb_chunk_config(),
        markdown in any::<bool>(),
    ) {
        let bytes = s.as_bytes();
        let splitter = TextSplitter::new(markdown, cfg);
        let mut raw = ChunkIndex::new();
        let mut out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut raw);
        merge_spans(&raw, &cfg, &mut out);

        // Equal SoA vector lengths.
        let n = out.starts.len();
        prop_assert_eq!(out.ends.len(), n);
        prop_assert_eq!(out.token_lens.len(), n);
        prop_assert_eq!(out.kinds.len(), n);

        let mut prev_start: Option<u32> = None;
        for i in 0..n {
            let start = out.starts[i] as usize;
            let end = out.ends[i] as usize;

            prop_assert!(start < end, "chunk {} has start >= end ({} >= {})", i, start, end);
            prop_assert!(end <= s.len(), "chunk {} end {} > len {}", i, end, s.len());
            prop_assert!(s.is_char_boundary(start), "chunk {} start {} not UTF-8 boundary", i, start);
            prop_assert!(s.is_char_boundary(end), "chunk {} end {} not UTF-8 boundary", i, end);

            if let Some(ps) = prev_start {
                prop_assert!(out.starts[i] > ps, "starts not strictly increasing at {}", i);
            }
            prev_start = Some(out.starts[i]);

            prop_assert!(
                out.token_lens[i] <= cfg.max_tokens,
                "chunk {} token_len {} > max_tokens {}",
                i,
                out.token_lens[i],
                cfg.max_tokens
            );
        }
    }
}

fn arb_adversarial_markdown() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        Just("# Heading LF\n".to_string()),
        Just("## عنوان CRLF\r\n".to_string()),
        Just("```rust\nfn main() {}\n```\n".to_string()),
        Just("~~~python\r\n# not a heading\r\n\r\nx = 1\r\n~~~\r\n".to_string()),
        Just("```outer\n~~~inner\nnested = true\n~~~\n# still in fence\n```\n".to_string()),
        Just(
            "~~~outer\r\n```inner\r\nnested = true\r\n```\r\n# still in fence\r\n~~~\r\n"
                .to_string()
        ),
        Just("```unclosed\nline inside unclosed fence\n# fake heading\n\n".to_string()),
        Just("~~~unclosed\r\nline inside unclosed tilde fence\r\n\r\n".to_string()),
        Just(
            "line one of long paragraph\nline two continues paragraph\nline three ends it\n"
                .to_string()
        ),
        Just("سطر اول پاراگراف فارسی 🚀\r\nسطر دوم ادامه دارد\r\n".to_string()),
        Just("\n".to_string()),
        Just("\r\n".to_string()),
        Just("   \t  \r\n".to_string()),
    ];
    proptest::collection::vec(piece, 0..32).prop_map(|parts| parts.concat())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn parallel_equals_sequential_adversarial_markdown(
        s in arb_adversarial_markdown(),
        cfg in arb_chunk_config(),
        markdown in any::<bool>(),
        num_shards in 2usize..=8usize,
    ) {
        let bytes = s.as_bytes();
        let splitter = TextSplitter::new(markdown, cfg);

        let mut seq_raw = ChunkIndex::new();
        let mut seq_out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut seq_raw);
        merge_spans(&seq_raw, &cfg, &mut seq_out);

        let mut par_out = ChunkIndex::new();
        chunk_slice_parallel_with_threshold(bytes, &splitter, &ByteDiv4, &cfg, 16, num_shards, &mut par_out)
            .unwrap();

        prop_assert_eq!(par_out.starts, seq_out.starts);
        prop_assert_eq!(par_out.ends, seq_out.ends);
        prop_assert_eq!(par_out.token_lens, seq_out.token_lens);
        prop_assert_eq!(par_out.kinds, seq_out.kinds);
    }
}

#[test]
fn parallel_equals_sequential_multimb_markdown_with_fences_and_persian() {
    let section = concat!(
        "# بخش اول Heading\n\n",
        "سلام دنیا این یک پاراگراف فارسی است با کاراکترهای چندبایتی 🚀 و متن انگلیسی.\n\n",
        "```rust\n",
        "// Inside fence: headings and blank lines must NOT split this block!\n",
        "# Not a heading\n\n",
        "fn compute(x: usize) -> usize { x * 2 + 1 }\n",
        "```\n\n",
        "~~~markdown\n",
        "# Also not a heading\n\n",
        "```nested\nvalue = 123\n```\n",
        "~~~\n\n",
    );

    let mut doc = String::with_capacity(PARALLEL_SLICE_THRESHOLD + 512 * 1024);
    while doc.len() <= PARALLEL_SLICE_THRESHOLD + 256 * 1024 {
        doc.push_str(section);
    }
    let bytes = doc.as_bytes();
    assert!(bytes.len() > PARALLEL_SLICE_THRESHOLD);

    for cfg in [
        ChunkConfig {
            max_tokens: 128,
            overlap_tokens: 0,
            min_chunk_tokens: 16,
        },
        ChunkConfig {
            max_tokens: 256,
            overlap_tokens: 64,
            min_chunk_tokens: 32,
        },
    ] {
        let splitter = TextSplitter::new(true, cfg);

        let mut seq_raw = ChunkIndex::new();
        let mut seq_out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut seq_raw);
        merge_spans(&seq_raw, &cfg, &mut seq_out);

        let mut par_out = ChunkIndex::new();
        chunk_large_slice_parallel(bytes, &splitter, &ByteDiv4, &cfg, &mut par_out).unwrap();

        assert_eq!(par_out.starts, seq_out.starts);
        assert_eq!(par_out.ends, seq_out.ends);
        assert_eq!(par_out.token_lens, seq_out.token_lens);
        assert_eq!(par_out.kinds, seq_out.kinds);
    }
}

fn arb_oversized_multilingual_prose() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        Just("English sentence ends cleanly. ".to_string()),
        Just("Value pi is 3.14159 and link https://example.com/a.b stays intact! ".to_string()),
        Just("Are quotes preserved? \"Yes!\" ".to_string()),
        Just("آیا این جمله فارسی درست شکسته می‌شود؟ بله» ".to_string()),
        Just("這是中文長句。下一個句子！還有嗎？".to_string()),
        Just("Emoji 🚀🔥✨ should never trigger false sentence matches ".to_string()),
        Just("short. ".to_string()),
    ];
    proptest::collection::vec(piece, 12..48).prop_map(|parts| parts.concat())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn oversized_multilingual_prose_invariants(
        s in arb_oversized_multilingual_prose(),
        max_tokens in 8u16..=64u16,
        num_shards in 2usize..=6usize,
    ) {
        let cfg = ChunkConfig {
            max_tokens,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let bytes = s.as_bytes();
        let splitter = TextSplitter::new(false, cfg);

        let mut seq_raw = ChunkIndex::new();
        let mut seq_out = ChunkIndex::new();
        splitter.split_into(bytes, &ByteDiv4, &mut seq_raw);
        merge_spans(&seq_raw, &cfg, &mut seq_out);

        let mut prev_start: Option<u32> = None;
        for i in 0..seq_out.len() {
            let start = seq_out.starts[i] as usize;
            let end = seq_out.ends[i] as usize;
            prop_assert!(start < end, "non-positive progress at {}", i);
            prop_assert!(s.is_char_boundary(start), "invalid UTF-8 start {}", start);
            prop_assert!(s.is_char_boundary(end), "invalid UTF-8 end {}", end);
            prop_assert!(std::str::from_utf8(seq_out.slice(i, bytes)).is_ok());
            if let Some(ps) = prev_start {
                prop_assert!(seq_out.starts[i] >= ps);
            }
            prev_start = Some(seq_out.starts[i]);
        }

        let mut par_out = ChunkIndex::new();
        chunk_slice_parallel_with_threshold(
            bytes,
            &splitter,
            &ByteDiv4,
            &cfg,
            16,
            num_shards,
            &mut par_out,
        )
        .unwrap();

        prop_assert_eq!(par_out.starts, seq_out.starts);
        prop_assert_eq!(par_out.ends, seq_out.ends);
        prop_assert_eq!(par_out.token_lens, seq_out.token_lens);
        prop_assert_eq!(par_out.kinds, seq_out.kinds);
    }

    #[test]
    fn metadata_parallel_equals_sequential_invariants(
        s in arb_adversarial_markdown(),
        cfg in arb_chunk_config(),
        num_shards in 2usize..=6usize,
    ) {
        let bytes = s.as_bytes();
        let splitter = TextSplitter::new(true, cfg);

        let (seq_idx, seq_meta) = splitter.split_with_metadata(bytes, &ByteDiv4).unwrap();
        let (par_idx, par_meta) = chunk_slice_parallel_with_threshold_and_metadata(
            bytes,
            &splitter,
            &ByteDiv4,
            &cfg,
            16,
            num_shards,
        )
        .unwrap();

        prop_assert_eq!(&par_idx.starts, &seq_idx.starts);
        prop_assert_eq!(&par_idx.ends, &seq_idx.ends);
        prop_assert_eq!(&par_meta, &seq_meta);

        prop_assert_eq!(seq_meta.len(), seq_idx.len());
        let mut prev_ls = 0u32;
        for i in 0..seq_meta.len() {
            let ls = seq_meta.line_starts[i];
            let le = seq_meta.line_ends[i];
            prop_assert!(ls >= 1, "line_start < 1 at {}", i);
            prop_assert!(ls <= le, "line_start {} > line_end {} at {}", ls, le, i);
            prop_assert!(ls >= prev_ls, "non-monotonic line_starts at {}", i);
            prev_ls = ls;
        }
    }

    #[test]
    fn diff_chunks_invariants(
        old_hashes in proptest::collection::vec(0u64..16u64, 0..64),
        new_hashes in proptest::collection::vec(0u64..16u64, 0..64),
    ) {
        let diff = rustchunk_core::diff_chunks(&old_hashes, &new_hashes);
        prop_assert_eq!(diff.unchanged_old.len(), diff.unchanged_new.len());
        prop_assert_eq!(diff.unchanged_old.len() + diff.removed.len(), old_hashes.len());
        prop_assert_eq!(diff.unchanged_new.len() + diff.added.len(), new_hashes.len());
        for (&oi, &ni) in diff.unchanged_old.iter().zip(diff.unchanged_new.iter()) {
            prop_assert_eq!(old_hashes[oi as usize], new_hashes[ni as usize]);
        }
        for w in diff.added.windows(2) {
            prop_assert!(w[0] < w[1], "added not strictly sorted: {:?}", diff.added);
        }
        for w in diff.removed.windows(2) {
            prop_assert!(w[0] < w[1], "removed not strictly sorted: {:?}", diff.removed);
        }
        for w in diff.unchanged_new.windows(2) {
            prop_assert!(w[0] < w[1], "unchanged_new not strictly sorted: {:?}", diff.unchanged_new);
        }
    }

    #[test]
    fn markdown_table_parallel_equals_sequential(
        rows in 2usize..=20usize,
        max_tokens in 14u16..=64u16,
        num_shards in 2usize..=5usize,
    ) {
        let mut doc = String::from("# Data\n\n| ID | Name | Value |\n| --- | --- | --- |\n");
        for r in 0..rows {
            doc.push_str(&format!("| {r} | item_{r} | {} |\n", r * 100));
        }
        doc.push_str("\nTrailing paragraph.\n");
        let bytes = doc.as_bytes();
        let cfg = ChunkConfig {
            max_tokens,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let splitter = TextSplitter::new(true, cfg);
        let (seq_idx, seq_meta) = splitter.split_with_metadata(bytes, &ByteDiv4).unwrap();
        let (par_idx, par_meta) = chunk_slice_parallel_with_threshold_and_metadata(
            bytes,
            &splitter,
            &ByteDiv4,
            &cfg,
            16,
            num_shards,
        )
        .unwrap();
        prop_assert_eq!(&par_idx.starts, &seq_idx.starts);
        prop_assert_eq!(&par_idx.ends, &seq_idx.ends);
        prop_assert_eq!(&par_idx.kinds, &seq_idx.kinds);
        prop_assert_eq!(&par_meta, &seq_meta);
    }

    #[test]
    fn html_and_json_splitters_never_panic_on_arbitrary_utf8(
        s in ".*",
        max_tokens in 4u16..=64u16,
    ) {
        let bytes = s.as_bytes();
        let cfg = ChunkConfig {
            max_tokens,
            overlap_tokens: 0,
            min_chunk_tokens: 0,
        };
        let (h_idx, h_meta) = rustchunk_core::HtmlSplitter::new(cfg)
            .split_with_metadata(bytes, &ByteDiv4)
            .unwrap();
        prop_assert_eq!(h_idx.len(), h_meta.len());
        for i in 0..h_idx.len() {
            let cs = h_idx.starts[i] as usize;
            let ce = h_idx.ends[i] as usize;
            prop_assert!(cs < ce && ce <= bytes.len());
            prop_assert!(s.is_char_boundary(cs) && s.is_char_boundary(ce));
            prop_assert!(matches!(
                rustchunk_core::ChunkKind::from(h_idx.kinds[i]),
                rustchunk_core::ChunkKind::HtmlBlock
            ));
        }

        let (j_idx, j_meta) = rustchunk_core::JsonSplitter::new(cfg)
            .split_with_metadata(bytes, &ByteDiv4)
            .unwrap();
        prop_assert_eq!(j_idx.len(), j_meta.len());
        for i in 0..j_idx.len() {
            let cs = j_idx.starts[i] as usize;
            let ce = j_idx.ends[i] as usize;
            prop_assert!(cs < ce && ce <= bytes.len());
            prop_assert!(s.is_char_boundary(cs) && s.is_char_boundary(ce));
        }
    }
}
