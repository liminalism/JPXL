//! End-to-end CLI tests for animation and embedded-preview decode flags.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn corpus(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/conformance/testcases")
        .join(case)
        .join("input.jxl")
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jpxl"))
        .args(args)
        .output()
        .expect("run jpxl binary")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jpxl_cli_anim_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_animated_decode_default_rejects_and_selection_flags_work() {
    let anim = corpus("animation_newtons_cradle");
    if !anim.exists() {
        return;
    }
    let dir = temp_dir("newtons");
    let anim_s = anim.to_str().expect("utf8");

    // 1. Default decode rejects multi-frame animation with an actionable error.
    let single_out = dir.join("single.png");
    let single_s = single_out.to_str().expect("utf8");
    let out = run(&["decode", anim_s, single_s]);
    assert!(
        !out.status.success(),
        "default decode must reject multi-frame animations"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--frame") && stderr.contains("--all-frames"),
        "expected actionable hint in stderr, got: {stderr}"
    );
    assert!(!single_out.exists());

    // 2. --frame 0 succeeds and writes a valid PNG.
    let f0_out = dir.join("f0.png");
    let f0_s = f0_out.to_str().expect("utf8");
    let out = run(&["decode", "--frame", "0", anim_s, f0_s]);
    assert!(
        out.status.success(),
        "--frame 0 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(f0_out.exists());

    // 3. --frame 999 fails cleanly with out-of-range error.
    let bad_out = dir.join("bad.png");
    let out = run(&[
        "decode",
        "--frame",
        "999",
        anim_s,
        bad_out.to_str().expect("utf8"),
    ]);
    assert!(!out.status.success());

    // 4. --preview on a stream without a preview fails explicitly.
    let prev_out = dir.join("prev.png");
    let out = run(&[
        "decode",
        "--preview",
        anim_s,
        prev_out.to_str().expect("utf8"),
    ]);
    assert!(!out.status.success());

    // 5. Mutually exclusive flag combinations fail cleanly.
    let out = run(&[
        "decode",
        "--frame",
        "0",
        "--all-frames",
        anim_s,
        dir.to_str().expect("utf8"),
    ]);
    assert!(!out.status.success());
    let out = run(&["decode", "--preview", "--frame", "0", anim_s, f0_s]);
    assert!(!out.status.success());

    // 6. --all-frames streams numbered PNGs + animation.json and refuses overwrite.
    let frames_dir = dir.join("frames");
    let frames_s = frames_dir.to_str().expect("utf8");
    let out = run(&["decode", "--all-frames", anim_s, frames_s]);
    assert!(
        out.status.success(),
        "--all-frames failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(frames_dir.join("frame-000000.png").exists());
    assert!(frames_dir.join("frame-000035.png").exists());
    assert!(!frames_dir.join("frame-000036.png").exists());
    let meta = std::fs::read_to_string(frames_dir.join("animation.json")).expect("animation.json");
    assert!(meta.contains("\"tps_numerator\""));
    assert!(meta.contains("\"frame-000000.png\""));

    // Re-running into the same directory refuses to overwrite existing files.
    let out = run(&["decode", "--all-frames", anim_s, frames_s]);
    assert!(
        !out.status.success(),
        "--all-frames must refuse to overwrite existing frame files"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
