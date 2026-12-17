//! CLI integration tests for lossless JPEG bitstream recompression
//! (`encode --lossless-jpeg`, `decode --reconstruct-jpeg`, and automatic
//! `.jpg` reconstruction from Part 2 containers carrying a `jbrd` box).

use std::path::PathBuf;
use std::process::Command;

fn jpxl_bin() -> &'static str {
    env!("CARGO_BIN_EXE_jpxl")
}

fn conformance_jpeg(case: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/conformance/testcases")
        .join(case)
        .join("reconstructed.jpg");
    p.exists().then_some(p)
}

#[test]
fn cli_encode_lossless_jpeg_and_decode_reconstruct_byte_exact() {
    let Some(orig_path) = conformance_jpeg("bench_oriented_brg") else {
        return;
    };
    let orig_bytes = std::fs::read(&orig_path).expect("read original jpg");

    let tmp = std::env::temp_dir().join("jpxl_cli_jpeg_roundtrip");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let jxl_path = tmp.join("recompressed.jxl");
    let auto_jpg_path = tmp.join("reconstructed_auto.jpg");
    let explicit_jpg_path = tmp.join("reconstructed_explicit.jpg");

    // 1. `jpxl encode --lossless-jpeg`
    let enc = Command::new(jpxl_bin())
        .args([
            "encode",
            "--lossless-jpeg",
            orig_path.to_str().expect("utf8"),
            jxl_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run encode");
    assert!(
        enc.status.success(),
        "encode --lossless-jpeg failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let jxl_bytes = std::fs::read(&jxl_path).expect("read jxl");
    assert!(
        jxl_bytes.len() < orig_bytes.len(),
        "expected recompressed JXL ({}) < original JPEG ({})",
        jxl_bytes.len(),
        orig_bytes.len()
    );

    // 2. Automatic reconstruction when output ends with `.jpg`
    let dec_auto = Command::new(jpxl_bin())
        .args([
            "decode",
            jxl_path.to_str().expect("utf8"),
            auto_jpg_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run auto decode");
    assert!(
        dec_auto.status.success(),
        "auto jpg decode failed: {}",
        String::from_utf8_lossy(&dec_auto.stderr)
    );
    assert_eq!(
        std::fs::read(&auto_jpg_path).expect("read auto jpg"),
        orig_bytes,
        "automatic `.jpg` decode must reconstruct exact original JPEG"
    );

    // 3. Explicit `--reconstruct-jpeg` flag
    let dec_exp = Command::new(jpxl_bin())
        .args([
            "decode",
            "--reconstruct-jpeg",
            jxl_path.to_str().expect("utf8"),
            explicit_jpg_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run explicit decode");
    assert!(
        dec_exp.status.success(),
        "explicit --reconstruct-jpeg failed: {}",
        String::from_utf8_lossy(&dec_exp.stderr)
    );
    assert_eq!(
        std::fs::read(&explicit_jpg_path).expect("read explicit jpg"),
        orig_bytes,
        "`--reconstruct-jpeg` must reconstruct exact original JPEG"
    );

    // 4. Reject combining `--lossless-jpeg` with `--quality`
    let bad = Command::new(jpxl_bin())
        .args([
            "encode",
            "--lossless-jpeg",
            "--quality",
            "85",
            orig_path.to_str().expect("utf8"),
            tmp.join("bad.jxl").to_str().expect("utf8"),
        ])
        .output()
        .expect("run bad encode");
    assert!(
        !bad.status.success(),
        "combining --lossless-jpeg and --quality must fail"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
