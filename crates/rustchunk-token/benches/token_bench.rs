use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rustchunk_core::TokenSizer;
use rustchunk_token::FastSimdEstimator;

const ONE_MIB: usize = 1024 * 1024;

fn repeat_to_size(seed: &[u8], target: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(target);
    while out.len() < target {
        let remaining = target - out.len();
        let take = remaining.min(seed.len());
        out.extend_from_slice(&seed[..take]);
    }
    out
}

fn bench_fast_simd_estimator(c: &mut Criterion) {
    let english_md = repeat_to_size(
        b"# RustChunk Architecture\n\n\
        RustChunk processes **large** Markdown documents, source files, and multilingual UTF-8 \
        text at multi-gigabyte-per-second throughput with zero heap allocations on the hot path.\n\n\
        - Deterministic SIMD bitmask estimation across AVX2, NEON, and SWAR\n\
        - Word boundary carry propagation across 8-, 16-, and 32-byte lanes\n\
        - Exact parity with scalar reference implementation\n\n",
        ONE_MIB,
    );

    let persian_utf8 = repeat_to_size(
        "سلام دنیا! این یک متن نمونه فارسی برای اندازه‌گیری سرعت تخمین توکن با دستورهای برداری است.\n\
        پشتیبانی از نویسه‌های چندبایتی یوتی‌اف-۸ بدون تخصیص حافظه اضافه انجام می‌شود.\n"
            .as_bytes(),
        ONE_MIB,
    );

    let code_sample = repeat_to_size(
        b"pub fn chunk_bytes<S: TokenSizer>(input: &[u8], sizer: &S, max_tokens: u16) -> Vec<usize> {\n\
            let mut cuts = Vec::new();\n\
            let mut offset = 0usize;\n\
            while offset < input.len() {\n\
                let end = (offset + 512).min(input.len());\n\
                if sizer.count_tokens(&input[offset..end]) > max_tokens {\n\
                    cuts.push(end);\n\
                }\n\
                offset = end;\n\
            }\n\
            cuts\n\
        }\n\n\
        export const mergeSpans = (spans: string[], limit: number): string[] => {\n\
            return spans.reduce<string[]>((acc, item) => acc.concat(item.length <= limit ? [item] : []), []);\n\
        };\n",
        ONE_MIB,
    );

    let estimator = FastSimdEstimator::new();
    let mut group = c.benchmark_group("fast_simd_estimator_1mib");
    group.throughput(Throughput::Bytes(ONE_MIB as u64));

    group.bench_function("english_markdown", |b| {
        b.iter(|| black_box(estimator.count_tokens(black_box(&english_md))))
    });
    group.bench_function("persian_utf8", |b| {
        b.iter(|| black_box(estimator.count_tokens(black_box(&persian_utf8))))
    });
    group.bench_function("rust_ts_code", |b| {
        b.iter(|| black_box(estimator.count_tokens(black_box(&code_sample))))
    });

    group.finish();
}

#[cfg(feature = "hf-tokenizer")]
fn bench_hf_tokenizer(c: &mut Criterion) {
    use rustchunk_core::text::TextSplitter;
    use rustchunk_core::{ChunkConfig, ChunkIndex, PreparedSizer};
    use rustchunk_token::HfTokenizerSizer;

    let fixture = r###"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [{ "id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }],
  "normalizer": { "type": "Lowercase" },
  "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": { "[UNK]": 0, "hello": 1, "world": 2, "rust": 3, "chunk": 4, "fast": 5, "zero": 6, "copy": 7, "text": 8, "data": 9 }
  }
}"###;
    let sizer = HfTokenizerSizer::from_bytes(fixture.as_bytes()).expect("hf fixture");
    let doc = "hello world rust chunk fast zero copy text data\n\n".repeat(200);
    let bytes = doc.as_bytes();
    let cfg = ChunkConfig {
        max_tokens: 64,
        overlap_tokens: 0,
        min_chunk_tokens: 0,
    };
    let splitter = TextSplitter::new(true, cfg);
    let mut out = ChunkIndex::new();

    let mut group = c.benchmark_group("hf_tokenizer");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("prepare_and_split_wordpiece", |b| {
        b.iter(|| {
            let prep = PreparedSizer::new(&sizer, black_box(bytes));
            out.clear();
            rustchunk_core::chunk_bytes(black_box(bytes), &splitter, &sizer, &cfg, &mut out)
                .unwrap();
            black_box((prep.count_range(bytes, 0, bytes.len()), out.len()))
        })
    });
    group.finish();
}

#[cfg(feature = "hf-tokenizer")]
criterion_group!(benches, bench_fast_simd_estimator, bench_hf_tokenizer);
#[cfg(not(feature = "hf-tokenizer"))]
criterion_group!(benches, bench_fast_simd_estimator);
criterion_main!(benches);
