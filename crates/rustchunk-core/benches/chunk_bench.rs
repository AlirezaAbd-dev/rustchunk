use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rustchunk_core::merge::merge_spans;
use rustchunk_core::text::TextSplitter;
use rustchunk_core::{
    ChunkConfig, ChunkIndex, ChunkKind, HtmlSplitter, JsonSplitter, Splitter, TokenSizer,
};

struct FastBenchSizer;
impl TokenSizer for FastBenchSizer {
    #[inline]
    fn count_tokens(&self, slice: &[u8]) -> u16 {
        slice.len().div_ceil(4).min(u16::MAX as usize) as u16
    }
}

fn bench_english_markdown(c: &mut Criterion) {
    let unit = "# Section Heading\n\nThis is a fast zero-copy chunker written in Rust using SIMD scanning and Structure-of-Arrays memory layout for high throughput.\n\n```rust\nfn process(buf: &[u8]) -> usize { buf.len() }\n```\n\n";
    let data = unit.repeat(8_000);
    let bytes = data.as_bytes();
    let cfg = ChunkConfig::default();
    let splitter = TextSplitter::new(true, cfg);
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();

    let mut group = c.benchmark_group("text_split");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("english_markdown", |b| {
        b.iter(|| {
            raw.clear();
            splitter.split_into(black_box(bytes), &FastBenchSizer, &mut raw);
            merge_spans(&raw, &cfg, &mut merged);
            black_box(merged.len())
        });
    });
    group.finish();
}

fn bench_multilingual_persian(c: &mut Criterion) {
    let unit = "# عنوان بخش\n\nاین یک متن آزمایشی فارسی و انگلیسی برای بررسی سرعت پردازش کاراکترهای چندبایتی UTF-8 در موتور Chunker است. Fast zero-copy scanning.\n\n";
    let data = unit.repeat(6_000);
    let bytes = data.as_bytes();
    let cfg = ChunkConfig::default();
    let splitter = TextSplitter::new(true, cfg);
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();

    let mut group = c.benchmark_group("utf8_split");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("english_persian_md", |b| {
        b.iter(|| {
            raw.clear();
            splitter.split_into(black_box(bytes), &FastBenchSizer, &mut raw);
            merge_spans(&raw, &cfg, &mut merged);
            black_box(merged.len())
        });
    });
    group.bench_function("english_persian_md_with_metadata", |b| {
        b.iter(|| {
            let (idx, meta) = splitter
                .split_with_metadata(black_box(bytes), &FastBenchSizer)
                .unwrap();
            black_box((idx.len(), meta.len()))
        });
    });
    group.finish();
}

fn bench_soa_merge(c: &mut Criterion) {
    let mut src = ChunkIndex::with_capacity(50_000);
    for i in 0..50_000u32 {
        src.push(i * 40, i * 40 + 40, ((i % 64) + 1) as u16, ChunkKind::Plain);
    }
    let cfg = ChunkConfig::default();
    let mut out = ChunkIndex::with_capacity(10_000);

    let mut group = c.benchmark_group("soa_merge");
    group.throughput(Throughput::Elements(src.len() as u64));
    group.bench_function("merge_50k_spans", |b| {
        b.iter(|| {
            merge_spans(black_box(&src), &cfg, &mut out);
            black_box(out.len())
        });
    });
    group.finish();
}

fn bench_oversized_prose(c: &mut Criterion) {
    let unit = "This is a long continuous prose paragraph without blank lines containing 3.14159 and https://example.com/path.html! آیا این جمله فارسی به درستی شکسته می‌شود؟ これは日本語の長い段落です。次の文は続きます！ ";
    let data = unit.repeat(2_500);
    let bytes = data.as_bytes();
    let cfg = ChunkConfig {
        max_tokens: 128,
        overlap_tokens: 0,
        min_chunk_tokens: 16,
    };
    let splitter = TextSplitter::new(false, cfg);
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();

    let mut group = c.benchmark_group("oversized_prose");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("en_fa_cjk_sentence_split", |b| {
        b.iter(|| {
            raw.clear();
            splitter.split_into(black_box(bytes), &FastBenchSizer, &mut raw);
            merge_spans(&raw, &cfg, &mut merged);
            black_box(merged.len())
        });
    });
    group.finish();
}

fn bench_compute_chunk_hashes(c: &mut Criterion) {
    let unit = "# عنوان بخش\n\nاین یک متن آزمایشی فارسی و انگلیسی برای بررسی سرعت پردازش کاراکترهای چندبایتی UTF-8 در موتور Chunker است. Fast zero-copy scanning.\n\n";
    let data = unit.repeat(6_000);
    let bytes = data.as_bytes();
    let cfg = ChunkConfig::default();
    let splitter = TextSplitter::new(true, cfg);
    let mut raw = ChunkIndex::new();
    let mut merged = ChunkIndex::new();
    splitter.split_into(bytes, &FastBenchSizer, &mut raw);
    merge_spans(&raw, &cfg, &mut merged);

    let mut group = c.benchmark_group("compute_chunk_hashes");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("xxh3_english_persian_md", |b| {
        b.iter(|| {
            black_box(rustchunk_core::compute_chunk_hashes(
                black_box(bytes),
                &merged,
            ))
        });
    });
    group.finish();
}

fn bench_html_split(c: &mut Criterion) {
    let unit = "<article><h1>Section Title</h1><script>const noise = 123;</script><p>Fast zero-copy HTML semantic block splitting with heading breadcrumbs.</p><ul><li>Item one</li><li>Item two</li></ul></article>\n";
    let data = unit.repeat(6_000);
    let bytes = data.as_bytes();
    let cfg = ChunkConfig::default();
    let splitter = HtmlSplitter::new(cfg);

    let mut group = c.benchmark_group("html_split");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("semantic_blocks", |b| {
        b.iter(|| {
            let idx = splitter.split(black_box(bytes), &FastBenchSizer).unwrap();
            black_box(idx.len())
        });
    });
    group.finish();
}

fn bench_json_openapi_split(c: &mut Criterion) {
    let mut entries = String::new();
    for i in 0..1_500 {
        if i > 0 {
            entries.push(',');
        }
        entries.push_str(&format!(
            "\"/v1/resource-{i}\":{{\"get\":{{\"summary\":\"Fetch resource {i} details\"}},\"post\":{{\"summary\":\"Create resource {i} record\"}}}}"
        ));
    }
    let data = format!(
        "{{\"openapi\":\"3.1.0\",\"info\":{{\"title\":\"Bench API\",\"version\":\"1.0.0\"}},\"paths\":{{{entries}}}}}"
    );
    let bytes = data.as_bytes();
    let cfg = ChunkConfig::default();
    let splitter = JsonSplitter::new(cfg);

    let mut group = c.benchmark_group("json_openapi_split");
    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function("openapi_paths", |b| {
        b.iter(|| {
            let idx = splitter.split(black_box(bytes), &FastBenchSizer).unwrap();
            black_box(idx.len())
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_english_markdown,
    bench_multilingual_persian,
    bench_oversized_prose,
    bench_soa_merge,
    bench_compute_chunk_hashes,
    bench_html_split,
    bench_json_openapi_split
);
criterion_main!(benches);
