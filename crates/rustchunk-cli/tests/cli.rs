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

#[test]
fn cli_metadata_jsonl_flag() {
    let exe = env!("CARGO_BIN_EXE_rustchunk");
    let dir = std::env::temp_dir().join(format!(
        "rustchunk_cli_meta_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let md = dir.join("doc.md");
    std::fs::write(&md, "# Title\n\n## Section\n\nHello world.\n").expect("write md");
    let py = dir.join("app.py");
    std::fs::write(
        &py,
        "class Calc:\n    def add(self, a, b):\n        return a + b\n",
    )
    .expect("write py");

    // Default without --metadata must NOT emit line_start.
    let default_out = Command::new(exe)
        .arg(&md)
        .args(["--format", "jsonl"])
        .output()
        .expect("run cli default");
    assert!(default_out.status.success());
    let default_str = String::from_utf8(default_out.stdout).unwrap();
    assert!(!default_str.contains("line_start"));

    // With --metadata on Markdown.
    let md_out = Command::new(exe)
        .arg(&md)
        .args([
            "--format",
            "jsonl",
            "--metadata",
            "--max-tokens",
            "6",
            "--min-tokens",
            "0",
        ])
        .output()
        .expect("run cli md metadata");
    assert!(md_out.status.success());
    let md_str = String::from_utf8(md_out.stdout).unwrap();
    assert!(md_str.contains("\"line_start\":"));
    assert!(md_str.contains("\"line_end\":"));
    assert!(md_str.contains("\"heading_path\":[\"Title\",\"Section\"]"));

    // With --metadata on Python AST.
    let py_out = Command::new(exe)
        .arg(&py)
        .args(["--format", "jsonl", "--metadata"])
        .output()
        .expect("run cli py metadata");
    assert!(py_out.status.success());
    let py_str = String::from_utf8(py_out.stdout).unwrap();
    assert!(py_str.contains("\"symbol\":\"add\""));
    assert!(py_str.contains("\"parent_symbol\":\"Calc\""));
    assert!(!default_str.contains("\"hash\":"));

    // Verify 16-char lowercase hex hash field on --metadata JSONL.
    let hash_prefix = "\"hash\":\"";
    let pos = py_str
        .find(hash_prefix)
        .expect("missing hash field in jsonl");
    let hex = &py_str[pos + hash_prefix.len()..pos + hash_prefix.len() + 16];
    assert!(
        hex.len() == 16
            && hex
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "expected 16-char lowercase hex hash, got {hex:?}"
    );
    assert_eq!(py_str.as_bytes()[pos + hash_prefix.len() + 16], b'"');

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_auto_detects_html_json_and_md_table_headers() {
    let dir = std::env::temp_dir().join(format!(
        "rustchunk_cli_phase2_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let html_path = dir.join("page.html");
    std::fs::write(
        &html_path,
        "<html><head><script>secret()</script></head><body><h1>Docs</h1><p>Hello HTML.</p></body></html>",
    )
    .unwrap();
    let json_path = dir.join("api.json");
    std::fs::write(
        &json_path,
        r#"{"openapi":"3.1.0","paths":{"/v1/items":{"get":{"summary":"List items with pagination and filtering support"},"post":{"summary":"Create an item in the store with full validation"}}}}"#,
    )
    .unwrap();
    let md_path = dir.join("table.md");
    std::fs::write(
        &md_path,
        "| Key | Value |\n| --- | --- |\n| alpha | 1000 |\n| beta | 2000 |\n| gamma | 3000 |\n| delta | 4000 |\n",
    )
    .unwrap();

    let exe = env!("CARGO_BIN_EXE_rustchunk");

    let html_out = Command::new(exe)
        .arg(&html_path)
        .args([
            "--format",
            "jsonl",
            "--metadata",
            "--max-tokens",
            "8",
            "--min-tokens",
            "0",
        ])
        .output()
        .expect("run cli html");
    assert!(html_out.status.success());
    let html_str = String::from_utf8(html_out.stdout).unwrap();
    assert!(html_str.contains("\"kind\":5"));
    assert!(html_str.contains("\"heading_path\":[\"Docs\"]"));

    let json_out = Command::new(exe)
        .arg(&json_path)
        .args([
            "--format",
            "jsonl",
            "--metadata",
            "--max-tokens",
            "32",
            "--min-tokens",
            "0",
        ])
        .output()
        .expect("run cli json");
    assert!(json_out.status.success());
    let json_str = String::from_utf8(json_out.stdout).unwrap();
    assert!(json_str.contains("\"kind\":6"));
    assert!(json_str.contains("\"symbol\":\"post\""));
    assert!(json_str.contains("\"parent_symbol\":\"/v1/items\""));

    let md_out = Command::new(exe)
        .arg(&md_path)
        .args([
            "--format",
            "jsonl",
            "--metadata",
            "--max-tokens",
            "18",
            "--min-tokens",
            "0",
        ])
        .output()
        .expect("run cli md table");
    assert!(md_out.status.success());
    let md_str = String::from_utf8(md_out.stdout).unwrap();
    assert!(md_str.contains("\"kind\":4"));
    assert!(md_str.contains("\"table_header\":\"| Key | Value |\\n| --- | --- |\\n\""));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_hf_tokenizer_file_and_error_without_file() {
    let exe = env!("CARGO_BIN_EXE_rustchunk");
    let dir = std::env::temp_dir().join(format!(
        "rustchunk_cli_hf_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let tok_path = dir.join("tokenizer.json");
    let tok_json = r###"{
  "version": "1.0",
  "truncation": { "max_length": 4, "strategy": "LongestFirst", "stride": 0, "direction": "Right" },
  "padding": { "strategy": { "Fixed": 16 }, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]" },
  "added_tokens": [
    { "id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    { "id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
  ],
  "normalizer": { "type": "Lowercase" },
  "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": { "[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "rust": 4, "chunk": 5, "fast": 6 }
  }
}"###;
    std::fs::write(&tok_path, tok_json).unwrap();

    let doc_path = dir.join("doc.txt");
    let text = "hello world rust chunk fast ".repeat(25); // 125 tokens, exceeds truncation=4
    std::fs::write(&doc_path, &text).unwrap();

    let out = Command::new(exe)
        .arg(&doc_path)
        .args([
            "--tokenizer-file",
            tok_path.to_str().unwrap(),
            "--format",
            "jsonl",
            "--metadata",
            "--max-tokens",
            "20",
            "--min-tokens",
            "0",
        ])
        .output()
        .expect("run cli hf");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.len() >= 6,
        "expected >= 6 chunks for 125 tokens at max_tokens=20, got {stdout}"
    );

    // `--tokenizer hf` without `--tokenizer-file` must fail cleanly.
    let err_out = Command::new(exe)
        .arg(&doc_path)
        .args(["--tokenizer", "hf"])
        .output()
        .expect("run cli hf missing file");
    assert!(!err_out.status.success());
    let stderr = String::from_utf8_lossy(&err_out.stderr);
    assert!(
        stderr.contains("--tokenizer-file"),
        "unexpected stderr: {stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
