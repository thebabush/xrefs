use std::path::Path;
use std::process::Command;

#[test]
fn rust_string_in_low_address_macho_text_const() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rust-str-macho.arm64");
    let output = Command::new(env!("CARGO_BIN_EXE_xr"))
        .args([
            "--rust",
            "--rust-min-blob",
            "8",
            "-k",
            "data_ptr",
            "-f",
            "jsonl",
            "-j",
            "1",
        ])
        .arg(fixture)
        .output()
        .expect("run xr");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = std::str::from_utf8(&output.stdout).expect("UTF-8 output");
    let strings: Vec<_> = stdout
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("JSONL record"))
        .filter_map(|record| record["string"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(strings, ["fixture string"]);
}
