use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rustchunk_ast::{AstLanguage, AstSplitter};
use rustchunk_core::{ChunkConfig, ChunkIndex, Splitter, TokenSizer};

struct FastBenchSizer;
impl TokenSizer for FastBenchSizer {
    #[inline]
    fn count_tokens(&self, slice: &[u8]) -> u16 {
        slice.len().div_ceil(4).min(u16::MAX as usize) as u16
    }
}

fn bench_lang(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    lang: AstLanguage,
    unit: &str,
    repeats: usize,
) {
    let data = unit.repeat(repeats);
    let bytes = data.as_bytes();
    let cfg = ChunkConfig::default();
    let splitter = AstSplitter::new(lang, cfg);
    let mut out = ChunkIndex::new();

    group.throughput(Throughput::Bytes(bytes.len() as u64));
    group.bench_function(name, |b| {
        b.iter(|| {
            out.clear();
            splitter.split_into(black_box(bytes), &FastBenchSizer, &mut out);
            black_box(out.len())
        });
    });
}

fn bench_ast_languages(c: &mut Criterion) {
    let mut group = c.benchmark_group("ast_split");
    #[cfg(feature = "lang-python")]
    bench_lang(
        &mut group,
        "python",
        AstLanguage::Python,
        "def compute(x: int, y: int) -> int:\n    return ((x * 31) + y) & 0xFFFF\n\n",
        1_000,
    );
    #[cfg(feature = "lang-rust")]
    bench_lang(
        &mut group,
        "rust",
        AstLanguage::Rust,
        "pub fn compute(x: u64, y: u64) -> u64 { x.wrapping_mul(31).wrapping_add(y) }\n\n",
        1_000,
    );
    #[cfg(feature = "lang-js")]
    bench_lang(
        &mut group,
        "javascript",
        AstLanguage::JavaScript,
        "export function compute(x, y) { return ((x * 31) + y) >>> 0; }\n\n",
        1_000,
    );
    #[cfg(feature = "lang-java")]
    bench_lang(
        &mut group,
        "java",
        AstLanguage::Java,
        "public class Calc { public int compute(int x, int y) { return x * 31 + y; } }\n\n",
        1_000,
    );
    #[cfg(feature = "lang-cpp")]
    bench_lang(
        &mut group,
        "cpp",
        AstLanguage::Cpp,
        "int compute(int x, int y) { return x * 31 + y; }\n\n",
        1_000,
    );
    #[cfg(feature = "lang-ruby")]
    bench_lang(
        &mut group,
        "ruby",
        AstLanguage::Ruby,
        "def compute(x, y)\n  x * 31 + y\nend\n\n",
        1_000,
    );
    group.finish();
}

criterion_group!(benches, bench_ast_languages);
criterion_main!(benches);
