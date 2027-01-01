use std::io::Write;
use std::process::Command;

#[test]
fn cli_runs_all_tokenizers_and_formats() {
    let exe = env!("CARGO_BIN_EXE_rustchunk");
    let unique = format!(
        "rustchunk_cli_test_{}_{}.md",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_path = std::env::temp_dir().join(unique);
    {
        let mut f = std::fs::File::create(&tmp_path).expect("create temp file");
        f.write_all(b"# Title\n\nHello world! \xd8\xb3\xd9\x84\xd8\xa7\xd9\x85.\n")
            .expect("write temp file");
    }

    #[cfg(feature = "bpe")]
    let tokenizers = ["heuristic", "cl100k", "o200k"];
    #[cfg(not(feature = "bpe"))]
    let tokenizers = ["heuristic"];

    for tok in tokenizers {
        for fmt in ["stats", "offsets", "jsonl"] {
            let output = Command::new(exe)
                .arg(&tmp_path)
                .args(["--tokenizer", tok, "--format", fmt])
                .output()
                .expect("run rustchunk cli");
            assert!(
                output.status.success(),
                "cli failed for tokenizer={tok} format={fmt}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
            assert!(!stdout.trim().is_empty(), "empty stdout for {tok}/{fmt}");
            if fmt == "jsonl" {
                for line in stdout.lines() {
                    assert!(line.starts_with('{') && line.ends_with('}'));
                }
            }
        }
    }

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn cli_ast_auto_and_code_modes_new_languages() {
    let exe = env!("CARGO_BIN_EXE_rustchunk");
    let cases = [
        (
            "js",
            "export function a() { return 1; }\n\nexport function b() { return 2; }\n",
        ),
        ("java", "public class Alpha {}\n\npublic class Beta {}\n"),
        (
            "c",
            "int add(int a, int b) { return a + b; }\n\nint sub(int a, int b) { return a - b; }\n",
        ),
        (
            "cpp",
            "int add(int a, int b) { return a + b; }\n\nclass Box {};\n",
        ),
        ("cs", "public class Foo {}\n\npublic class Bar {}\n"),
        ("rb", "def alpha\n  1\nend\n\ndef beta\n  2\nend\n"),
    ];

    let dir = std::env::temp_dir().join(format!(
        "rustchunk_cli_ast_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    for (ext, body) in cases {
        let path = dir.join(format!("sample.{ext}"));
        std::fs::write(&path, body).expect("write sample");

        for mode in ["auto", "code"] {
            let output = Command::new(exe)
                .arg(&path)
                .args([
                    "--mode",
                    mode,
                    "--max-tokens",
                    "16",
                    "--min-tokens",
                    "1",
                    "--format",
                    "offsets",
                ])
                .output()
                .expect("run rustchunk cli");
            assert!(
                output.status.success(),
                "cli failed for ext={ext} mode={mode}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stdout = String::from_utf8(output.stdout).expect("valid utf8");
            let kinds: Vec<&str> = stdout
                .lines()
                .filter_map(|line| line.split('\t').nth(4))
                .collect();
            assert!(!kinds.is_empty(), "no chunks for ext={ext} mode={mode}");
            assert!(
                kinds.iter().all(|&k| k == "3"),
                "expected AstSymbol kind=3 for ext={ext} mode={mode}, got {kinds:?}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
