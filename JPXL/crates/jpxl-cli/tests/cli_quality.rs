//! PR 1 CLI surface for the perceptual quality controller.
//!
//! Drives the built `jpxl` binary on a small generated PPM through the
//! perceptual path (the printed report line carries the resolved target) and
//! the score-100 lossless route.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A P6 PPM gradient written to a fresh temp directory for one test.
fn fixture(name: &str, width: u32, height: u32) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("jpxl_cli_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let input = dir.join("in.ppm");
    let output = dir.join("out.jxl");

    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height {
        for x in 0..width {
            let r = u8::try_from((x * 3) % 256).unwrap_or(0);
            let g = u8::try_from((y * 5) % 256).unwrap_or(0);
            let b = u8::try_from((x + y) % 256).unwrap_or(0);
            ppm.extend_from_slice(&[r, g, b]);
        }
    }
    std::fs::write(&input, &ppm).expect("write ppm");
    (input, output)
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jpxl"))
        .args(args)
        .output()
        .expect("run jpxl binary")
}

fn encode(input: &Path, output: &Path, extra: &[&str]) -> Output {
    let mut args = vec!["encode"];
    args.extend_from_slice(extra);
    let input = input.to_str().expect("utf8 input path");
    let output = output.to_str().expect("utf8 output path");
    args.push(input);
    args.push(output);
    run(&args)
}

#[test]
fn quality_default_is_70_fast_85_balanced() {
    let (input, output) = fixture("quality_default", 64, 64);

    // Balanced is the default effort, so `--quality` with no number resolves
    // to 85; the controller's report line carries the resolved target.
    let balanced = encode(&input, &output, &["--quality", "--threads", "1"]);
    assert_eq!(
        balanced.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&balanced.stderr)
    );
    let stdout = String::from_utf8_lossy(&balanced.stdout);
    assert!(
        stdout.contains("quality_target=85.0000") && stdout.contains("effort=balanced"),
        "balanced default score should be 85: {stdout}"
    );

    // `--effort fast` lowers the default to 70.
    let fast = encode(
        &input,
        &output,
        &["--effort", "fast", "--quality", "--threads", "1"],
    );
    assert_eq!(
        fast.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&fast.stderr)
    );
    let stdout = String::from_utf8_lossy(&fast.stdout);
    assert!(
        stdout.contains("quality_target=70.0000") && stdout.contains("effort=fast"),
        "fast default score should be 70: {stdout}"
    );
}

#[test]
fn quality_100_routes_to_lossless() {
    let (input, output) = fixture("quality_100", 64, 64);
    let out = encode(&input, &output, &["--quality", "100"]);
    assert_eq!(out.status.code(), Some(0), "score 100 encodes");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("quality_target=100.0000"),
        "expected the perceptual line: {stdout}"
    );
    assert!(
        stdout.contains("status=routed_to_lossless"),
        "score 100 routes to lossless: {stdout}"
    );
    assert!(
        stdout.contains("metric=ssimulacra2-jpxl-2"),
        "the metric version is reported: {stdout}"
    );
    assert!(output.exists() && output.metadata().map(|m| m.len()).unwrap_or(0) > 0);
}

#[test]
fn conflicting_targets_rejected() {
    let (input, output) = fixture("conflict", 64, 64);

    let quality_then_bpp = encode(&input, &output, &["--quality", "100", "--bpp", "1.0"]);
    assert_eq!(quality_then_bpp.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&quality_then_bpp.stderr);
    assert!(
        stderr.contains("one lossy target"),
        "conflicting targets rejected: {stderr}"
    );

    let bpp_then_global = encode(&input, &output, &["--bpp", "1.0", "--global-scale", "1000"]);
    assert_eq!(bpp_then_global.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&bpp_then_global.stderr);
    assert!(stderr.contains("one lossy target"), "{stderr}");
}

/// The 64x64 gradient tops out below 99.99 on this metric (8-bit sRGB + XYB
/// float precision floor), so `--quality 99.99 --effort fast` is a
/// deterministic miss. Without a fallback the CLI must fail, exit 1, and leave
/// no output file behind.
#[test]
fn an_unmet_quality_refuses_by_default_and_writes_nothing() {
    let (input, output) = fixture("quality_refused", 64, 64);
    let out = encode(
        &input,
        &output,
        &["--effort", "fast", "--quality", "99.99", "--threads", "1"],
    );
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("quality target not met"),
        "the refusal names itself: {stderr}"
    );
    assert!(
        !output.exists(),
        "a refused encode must not create the output file"
    );
}

#[test]
fn quality_fallback_lossless_emits_and_says_so() {
    let (input, output) = fixture("quality_fb_lossless", 64, 64);
    let out = encode(
        &input,
        &output,
        &[
            "--effort",
            "fast",
            "--quality",
            "99.99",
            "--quality-fallback",
            "lossless",
            "--threads",
            "1",
        ],
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("status=fallback_lossless") && stdout.contains("achieved=100.0000"),
        "the fallback is reported: {stdout}"
    );
    assert!(output.exists() && output.metadata().map(|m| m.len()).unwrap_or(0) > 0);
    let info = run(&["info", output.to_str().expect("utf8 path")]);
    assert_eq!(info.status.code(), Some(0), "output is a JPEG XL stream");
}

#[test]
fn quality_fallback_best_effort_emits_the_under_target_stream() {
    let (input, output) = fixture("quality_fb_best_effort", 64, 64);
    let out = encode(
        &input,
        &output,
        &[
            "--effort",
            "fast",
            "--quality",
            "99.99",
            "--quality-fallback",
            "best-effort",
            "--threads",
            "1",
        ],
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("status=saturated_top"),
        "the true terminal status is reported: {stdout}"
    );
    assert!(output.exists() && output.metadata().map(|m| m.len()).unwrap_or(0) > 0);
}

#[test]
fn a_bad_quality_fallback_value_is_rejected() {
    let (input, output) = fixture("quality_fb_bad", 64, 64);
    let out = encode(
        &input,
        &output,
        &["--quality", "--quality-fallback", "nope"],
    );
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("`--quality-fallback` needs"), "{stderr}");
}

#[test]
fn global_scale_encodes() {
    let (input, output) = fixture("global_scale", 64, 64);
    let out = encode(&input, &output, &["--global-scale", "32768"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "fixed-quantizer encode succeeds: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(output.exists());
    assert!(output.metadata().map(|m| m.len()).unwrap_or(0) > 0);

    // The emitted stream is recognised as JPEG XL.
    let info = run(&["info", output.to_str().expect("utf8 path")]);
    assert_eq!(info.status.code(), Some(0), "output is a JPEG XL stream");
}

#[test]
fn perceptual_metric_hybrid_and_compare_report_ringing() {
    let (input, output) = fixture("hybrid_metric", 64, 64);
    let out = encode(
        &input,
        &output,
        &[
            "--effort",
            "fast",
            "--quality",
            "75",
            "--perceptual-metric",
            "hybrid",
            "--threads",
            "1",
        ],
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("metric=jpxl-hybrid-perceptual-1"),
        "expected hybrid metric version: {stdout}"
    );

    let decoded = input.with_file_name("dec.ppm");
    let dec = run(&[
        "decode",
        output.to_str().expect("utf8"),
        decoded.to_str().expect("utf8"),
    ]);
    assert_eq!(dec.status.code(), Some(0), "decode hybrid jxl");

    let cmp = run(&[
        "compare",
        input.to_str().expect("utf8"),
        decoded.to_str().expect("utf8"),
    ]);
    assert_eq!(cmp.status.code(), Some(0), "compare outputs");
    let cmp_out = String::from_utf8_lossy(&cmp.stdout);
    assert!(
        cmp_out.contains("hybrid_jpxl=")
            && cmp_out.contains("hybrid_jpxl_version=jpxl-hybrid-perceptual-1")
            && cmp_out.contains("ringing_l8="),
        "compare should report hybrid and ringing: {cmp_out}"
    );
}

#[test]
fn lossy_greyscale_pgm_and_transparent_rgba_png_encode_via_cli() {
    let dir = std::env::temp_dir().join(format!("jpxl_cli_gray_rgba_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 1. 64x64 P5 PGM -> lossy VarDCT greyscale.
    let pgm_path = dir.join("gray.pgm");
    let pgm_jxl = dir.join("gray.jxl");
    let mut pgm = b"P5\n64 64\n255\n".to_vec();
    for y in 0..64u32 {
        for x in 0..64u32 {
            pgm.push(u8::try_from((x * 3 + y * 2) % 256).unwrap_or(0));
        }
    }
    std::fs::write(&pgm_path, &pgm).expect("write pgm");
    let out = encode(
        &pgm_path,
        &pgm_jxl,
        &["--effort", "fast", "--quality", "80", "--threads", "1"],
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "greyscale lossy failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let jxl_bytes = std::fs::read(&pgm_jxl).expect("read gray jxl");
    let decoded = jpxl::decode(&jxl_bytes).expect("decode gray jxl");
    assert_eq!(
        (decoded.width, decoded.height, decoded.num_colour_channels),
        (64, 64, 1)
    );

    // 2. 64x64 RGBA8 PNG with transparency -> preserved by default in both lossless & lossy.
    let png_path = dir.join("alpha.png");
    let png_jxl = dir.join("alpha.jxl");
    let mut rgba = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64u32 {
        for x in 0..64u32 {
            rgba.extend_from_slice(&[
                u8::try_from((x * 4) % 256).unwrap_or(0),
                u8::try_from((y * 4) % 256).unwrap_or(0),
                128,
                u8::try_from(((x + y) * 2) % 256).unwrap_or(0),
            ]);
        }
    }
    // Encode an uncompressed minimal PNG via `jpxl decode` roundtrip? No: write via `jpxl::Encoder` -> `jpxl decode alpha.jxl alpha.png`!
    let seed_jxl = dir.join("seed_alpha.jxl");
    let seed_bytes = jpxl::Encoder::new()
        .encode_rgba8(64, 64, &rgba)
        .expect("seed rgba");
    std::fs::write(&seed_jxl, &seed_bytes).expect("write seed");
    let dec_png = run(&[
        "decode",
        seed_jxl.to_str().expect("utf8"),
        png_path.to_str().expect("utf8"),
    ]);
    assert_eq!(dec_png.status.code(), Some(0), "decode seed alpha png");

    let enc_lossy = encode(
        &png_path,
        &png_jxl,
        &["--effort", "fast", "--quality", "75", "--threads", "1"],
    );
    assert_eq!(
        enc_lossy.status.code(),
        Some(0),
        "rgba lossy failed: {}",
        String::from_utf8_lossy(&enc_lossy.stderr)
    );
    let alpha_jxl_bytes = std::fs::read(&png_jxl).expect("read alpha jxl");
    let dec_alpha = jpxl::decode(&alpha_jxl_bytes).expect("decode alpha jxl");
    assert_eq!(dec_alpha.planes.len(), 4, "alpha plane preserved");
    assert_eq!(dec_alpha.num_colour_channels, 3);
}

#[test]
fn cli_text_routing_is_default_on_with_opt_out_and_compat_flag() {
    let dir = std::env::temp_dir().join(format!("jpxl_cli_text_routing_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 256x256 two-colour stroke pattern: census-sparse, crisp-edged.
    let (w, h) = (256u32, 256u32);
    let input = dir.join("text.ppm");
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let px = if (x / 3 + y / 7) % 2 == 0 {
                [20u8, 20, 20]
            } else {
                [250u8, 250, 245]
            };
            rgb.extend_from_slice(&px);
            ppm.extend_from_slice(&px);
        }
    }
    std::fs::write(&input, &ppm).expect("write text ppm");

    let default_jxl = dir.join("default.jxl");
    let no_route_jxl = dir.join("no_route.jxl");
    let explicit_jxl = dir.join("explicit.jxl");

    let default_out = encode(
        &input,
        &default_jxl,
        &[
            "--quality",
            "85",
            "--quality-fallback",
            "best-effort",
            "--threads",
            "1",
        ],
    );
    assert_eq!(
        default_out.status.code(),
        Some(0),
        "default encode failed: {}",
        String::from_utf8_lossy(&default_out.stderr)
    );
    let default_stdout = String::from_utf8_lossy(&default_out.stdout);
    assert!(
        default_stdout.contains("achieved=100.0000") && default_stdout.contains("status=met"),
        "default `--quality` should route text to exact candidate: {default_stdout}"
    );

    let no_route_out = encode(
        &input,
        &no_route_jxl,
        &[
            "--no-text-routing",
            "--quality",
            "85",
            "--quality-fallback",
            "best-effort",
            "--threads",
            "1",
        ],
    );
    assert_eq!(
        no_route_out.status.code(),
        Some(0),
        "--no-text-routing encode failed: {}",
        String::from_utf8_lossy(&no_route_out.stderr)
    );
    let no_route_stdout = String::from_utf8_lossy(&no_route_out.stdout);
    assert!(
        !no_route_stdout.contains("achieved=100.0000"),
        "--no-text-routing must disable routed lossless candidate: {no_route_stdout}"
    );

    let explicit_out = encode(
        &input,
        &explicit_jxl,
        &[
            "--text-routing",
            "--quality",
            "85",
            "--quality-fallback",
            "best-effort",
            "--threads",
            "1",
        ],
    );
    assert_eq!(
        explicit_out.status.code(),
        Some(0),
        "--text-routing compat flag failed: {}",
        String::from_utf8_lossy(&explicit_out.stderr)
    );

    let default_bytes = std::fs::read(&default_jxl).expect("read default jxl");
    let no_route_bytes = std::fs::read(&no_route_jxl).expect("read no_route jxl");
    let explicit_bytes = std::fs::read(&explicit_jxl).expect("read explicit jxl");
    assert_eq!(
        default_bytes, explicit_bytes,
        "`--text-routing` must remain accepted and match default output"
    );
    assert!(
        default_bytes.len() <= no_route_bytes.len(),
        "default routed ({}) should not exceed --no-text-routing ({})",
        default_bytes.len(),
        no_route_bytes.len()
    );

    let decoded = jpxl::decode(&default_bytes).expect("decode default routed");
    let decoded_rgb: Vec<u8> = decoded
        .interleaved_colour()
        .into_iter()
        .map(|s| u8::try_from(s).unwrap_or(u8::MAX))
        .collect();
    assert_eq!(decoded_rgb, rgb, "default routed output is exact");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_decode_tone_map_and_display_nits_flags() {
    let dir = std::env::temp_dir().join(format!("jpxl_cli_tone_map_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Encode a 32x32 linear-f32 JXL image so tone mapping visibly transforms linear -> sRGB.
    let (w, h) = (32u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            #[allow(
                clippy::cast_precision_loss,
                reason = "small test dimensions 32x32 are exact in f32"
            )]
            {
                rgb.push((x as f32 / w as f32) * 0.9);
                rgb.push((y as f32 / h as f32) * 0.7);
                rgb.push(0.25);
            }
        }
    }
    let jxl_bytes = jpxl::Encoder::new()
        .with_colour_space(jpxl::ColourSpace::LinearSrgb)
        .with_target_bpp(2.0)
        .expect("bpp")
        .with_effort(jpxl::Effort::Fast)
        .with_threads(1)
        .expect("threads")
        .encode_rgb_f32_linear(w, h, &rgb)
        .expect("encode linear f32");

    let input = dir.join("hdr.jxl");
    std::fs::write(&input, &jxl_bytes).expect("write hdr jxl");
    let input_s = input.to_str().expect("utf8");

    let as_stored = dir.join("as_stored.ppm");
    let bare = dir.join("bare.ppm");
    let rec_space = dir.join("rec_space.ppm");
    let rec_eq = dir.join("rec_eq.ppm");
    let nits_only = dir.join("nits_only.ppm");
    let nits_explicit = dir.join("nits_explicit.ppm");
    let reinhard = dir.join("reinhard.ppm");
    let hable = dir.join("hable.ppm");

    for (label, args) in [
        (
            "as_stored",
            vec!["decode", input_s, as_stored.to_str().expect("utf8")],
        ),
        (
            "bare --tone-map",
            vec![
                "decode",
                "--tone-map",
                input_s,
                bare.to_str().expect("utf8"),
            ],
        ),
        (
            "--tone-map rec2408",
            vec![
                "decode",
                "--tone-map",
                "rec2408",
                input_s,
                rec_space.to_str().expect("utf8"),
            ],
        ),
        (
            "--tone-map=rec2408",
            vec![
                "decode",
                "--tone-map=rec2408",
                input_s,
                rec_eq.to_str().expect("utf8"),
            ],
        ),
        (
            "--display-nits 100",
            vec![
                "decode",
                "--display-nits",
                "100",
                input_s,
                nits_only.to_str().expect("utf8"),
            ],
        ),
        (
            "--tone-map rec2408 --display-nits 100",
            vec![
                "decode",
                "--tone-map",
                "rec2408",
                "--display-nits",
                "100",
                input_s,
                nits_explicit.to_str().expect("utf8"),
            ],
        ),
        (
            "--tone-map reinhard --display-nits 100",
            vec![
                "decode",
                "--tone-map",
                "reinhard",
                "--display-nits",
                "100",
                input_s,
                reinhard.to_str().expect("utf8"),
            ],
        ),
        (
            "--tone-map=hable --display-nits=150",
            vec![
                "decode",
                "--tone-map=hable",
                "--display-nits=150",
                input_s,
                hable.to_str().expect("utf8"),
            ],
        ),
    ] {
        let out = run(&args);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{label} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let as_stored_bytes = std::fs::read(&as_stored).expect("read as_stored");
    let bare_bytes = std::fs::read(&bare).expect("read bare");
    let rec_space_bytes = std::fs::read(&rec_space).expect("read rec_space");
    let rec_eq_bytes = std::fs::read(&rec_eq).expect("read rec_eq");
    let nits_only_bytes = std::fs::read(&nits_only).expect("read nits_only");
    let nits_explicit_bytes = std::fs::read(&nits_explicit).expect("read nits_explicit");

    assert!(bare_bytes.starts_with(b"P6\n"));
    assert_ne!(
        bare_bytes, as_stored_bytes,
        "tone-mapped output must differ from as-stored linear output"
    );
    assert_eq!(bare_bytes, rec_space_bytes);
    assert_eq!(bare_bytes, rec_eq_bytes);
    assert_eq!(
        nits_only_bytes, nits_explicit_bytes,
        "`--display-nits` implies `--tone-map rec2408`"
    );

    // Invalid option values and conflict with `--reconstruct-jpeg` are rejected.
    let bad_out = dir.join("bad.ppm");
    let bad_s = bad_out.to_str().expect("utf8");
    for (label, args) in [
        (
            "invalid method",
            vec!["decode", "--tone-map=bogus", input_s, bad_s],
        ),
        (
            "zero display-nits",
            vec!["decode", "--display-nits", "0", input_s, bad_s],
        ),
        (
            "negative display-nits",
            vec!["decode", "--display-nits", "-10", input_s, bad_s],
        ),
        (
            "nan display-nits",
            vec!["decode", "--display-nits", "nan", input_s, bad_s],
        ),
        (
            "inf display-nits",
            vec!["decode", "--display-nits", "inf", input_s, bad_s],
        ),
        (
            "non-numeric display-nits",
            vec!["decode", "--display-nits", "abc", input_s, bad_s],
        ),
        (
            "conflict --tone-map + --reconstruct-jpeg",
            vec!["decode", "--tone-map", "--reconstruct-jpeg", input_s, bad_s],
        ),
        (
            "conflict --display-nits + --reconstruct-jpeg",
            vec![
                "decode",
                "--display-nits",
                "100",
                "--reconstruct-jpeg",
                input_s,
                bad_s,
            ],
        ),
    ] {
        let out = run(&args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label} should fail with exit 1; stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
