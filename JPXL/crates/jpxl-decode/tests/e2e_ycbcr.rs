// SPDX-License-Identifier: MIT
//! End-to-end `do_YCbCr` colour reconstruction (18181-1 L.3), for the two
//! corpus streams with `jpeg_upsampling == [0, 0, 0]` (no J.2 chroma
//! upsampling needed): `bench_oriented_brg`/`_5` and
//! `grayscale_jpeg`/`_5`. Both also incidentally exercise I.2.4 `RAW`
//! dequantization matrices, which `cjxl`'s JPEG-recompression path emits for
//! every `do_YCbCr` stream this decoder has seen (real JPEG quantization
//! tables, carried through unchanged) — see `vardct::render::ycbcr_to_rgb`
//! and `vardct::dequant_matrix::RawMatrixContext`.
//!
//! `cafe`/`_5` is NOT covered here: its `jpeg_upsampling` is `[0, 1, 0]`
//! (chroma-**and**-luma-subsampled — the corpus deliberately does not put
//! the subsampled channel at index 0 or 2, which would be indistinguishable
//! from a channel-order bug), which needs J.2's triangle filter. That stays
//! refused (`18181-1 J.2`).
//!
//! Both corpus streams carry a `reconstructed_jpeg` box (jbrd); this decoder
//! never reconstructs the original JPEG — it parses/skips the box and grades
//! pixels only, per this wave's brief.
//!
//! Same slow-test convention as the other corpus rungs.

use std::path::{Path, PathBuf};

use jpxl_conformance::{FloatImage, Similarity, similarity};
use jpxl_core::limits::Limits;
use jpxl_decode::{DecodedImage, decode};

fn corpus(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/conformance/testcases")
        .join(case)
}

fn as_float_image(image: &DecodedImage) -> FloatImage {
    let pixels = image.width as usize * image.height as usize;
    let planes = image
        .float_planes
        .as_ref()
        .expect("a do_YCbCr decode routes through the float pipeline");
    let mut samples = Vec::with_capacity(pixels * planes.len());
    for y in 0..image.height {
        for x in 0..image.width {
            for plane in planes {
                samples.push(plane.get(x, y));
            }
        }
    }
    FloatImage {
        frames: 1,
        height: image.height,
        width: image.width,
        channels: u32::try_from(planes.len()).expect("a sane channel count"),
        samples,
    }
}

fn decode_fixture(path: &Path) -> DecodedImage {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    decode(&bytes, &Limits::default()).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn read_npy(path: &Path) -> FloatImage {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    FloatImage::from_npy(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn grade(label: &str, ours: &FloatImage, reference: &FloatImage) -> Similarity {
    assert_eq!(
        (ours.width, ours.height, ours.channels),
        (reference.width, reference.height, reference.channels),
        "{label}: 18181-3 4.2 condition 1 (shape) failed"
    );
    let report = similarity(ours, reference).expect("same shape");
    println!(
        "{label}: peak {:.8}, channel peak {:?}, channel RMSE {:?}",
        report.peak_error, report.channel_peak, report.channel_rmse
    );
    report
}

fn assert_conforms(label: &str, report: &Similarity, peak: f32, rmse: f32) {
    assert!(
        report.conforms(peak, rmse),
        "{label}: peak {:.8} (limit {peak}), channel RMSE {:?} (limit {rmse})",
        report.peak_error,
        report.channel_rmse
    );
}

fn corpus_thresholds(case: &Path) -> Option<(f32, f32)> {
    let text = std::fs::read_to_string(case.join("test.json")).ok()?;
    let find = |key: &str| -> Option<f32> {
        text.lines()
            .find(|l| l.contains(key))
            .and_then(|l| l.split(':').nth(1))
            .map(|v| v.trim().trim_end_matches(',').to_owned())
            .and_then(|v| v.parse().ok())
    };
    Some((find("peak_error")?, find("rms_error")?))
}

fn slow_tests_enabled() -> bool {
    !cfg!(debug_assertions) || std::env::var_os("JPXL_SLOW_TESTS").is_some()
}

fn corpus_rung(case: &str, expected_size: (u32, u32)) {
    let dir = corpus(case);
    let input = dir.join("input.jxl");
    let reference = dir.join("reference_image.npy");
    if !input.exists() || !reference.exists() {
        eprintln!("skipping corpus {case}: not fetched (see tools/fetch-conformance.sh)");
        return;
    }
    if !slow_tests_enabled() {
        eprintln!(
            "skipping corpus {case}: slow unoptimized. Re-run with --release, \
             or set JPXL_SLOW_TESTS=1."
        );
        return;
    }

    let image = decode_fixture(&input);
    assert_eq!(
        (image.width, image.height),
        expected_size,
        "{case}: output size"
    );
    let report = grade(case, &as_float_image(&image), &read_npy(&reference));
    let (peak, rmse) = corpus_thresholds(&dir).unwrap_or_else(|| panic!("{case}/test.json"));
    assert_conforms(case, &report, peak, rmse);
}

/// `jpeg_upsampling == [0, 0, 0]`, RGB, orientation 90-degree rotate
/// (500x606 stored -> 606x500 displayed) plus a RAW dequantization matrix.
#[test]
fn corpus_bench_oriented_brg() {
    corpus_rung("bench_oriented_brg", (606, 500));
}

#[test]
fn corpus_bench_oriented_brg_5() {
    corpus_rung("bench_oriented_brg_5", (606, 500));
}

/// `jpeg_upsampling == [0, 0, 0]`, greyscale `colour_encoding` — the R'G'B'
/// planes L.3 produces are identical (a genuinely grey source), and
/// `assemble_float` keeps only the first when `colour_encoding.is_grey()`.
#[test]
fn corpus_grayscale_jpeg() {
    corpus_rung("grayscale_jpeg", (200, 200));
}

#[test]
fn corpus_grayscale_jpeg_5() {
    corpus_rung("grayscale_jpeg_5", (200, 200));
}

/// `jpeg_upsampling == [0, 1, 0]` (4:2:0 chroma subsampling in `[Cb, Y, Cr]`
/// order) — exercises F.2 subsampled grids, I.4 unaligned varblock skipping,
/// J.2 separable triangle upsampling, RAW dequantization matrices, and L.3.
#[test]
fn corpus_cafe() {
    corpus_rung("cafe", (1280, 1600));
}

#[test]
fn corpus_cafe_5() {
    corpus_rung("cafe_5", (1280, 1600));
}

/// 3-component Adobe RGB JPEG (`!xyb_encoded && !do_ycbcr` VarDCT, 18181-1 L.1):
/// verifies pixel decode directly produces `[R, G, B]` matching `djxl` on a
/// real `cjxl --lossless_jpeg=1` Adobe RGB JPEG container.
#[test]
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "test builds a tiny 8x8 Adobe RGB JPEG and checks its decoded pixels"
)]
fn adobe_rgb_vardct_pixel_decode_matches_djxl() {
    use jpxl_conformance::{OracleKind, OutputFormat, oracle};

    let Some(djxl) = oracle::find(OracleKind::Djxl) else {
        eprintln!("skipping adobe_rgb_vardct_pixel_decode_matches_djxl: no djxl oracle");
        return;
    };
    let cjxl = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle-bin/cjxl.exe");
    let cjxl_unix = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle-bin/cjxl");
    let cjxl_bin = if cjxl.exists() {
        cjxl
    } else if cjxl_unix.exists() {
        cjxl_unix
    } else {
        eprintln!("skipping adobe_rgb_vardct_pixel_decode_matches_djxl: no cjxl oracle");
        return;
    };

    // Build a minimal 8x8 3-component Adobe RGB JPEG (APP14 transform = 0,
    // component IDs 'R','G','B', Q = 8 everywhere, DC = [72, 0, -64] => RGB = [200, 128, 64]).
    let mut jpg = Vec::new();
    jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
    jpg.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]); // APP14 Adobe transform=0 (RGB)
    jpg.extend_from_slice(b"Adobe");
    jpg.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00]);
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]); // DQT id=0, all 8
    jpg.extend_from_slice(&[8u8; 64]);
    jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03]); // SOF0 8x8
    jpg.extend_from_slice(&[b'R', 0x11, 0, b'G', 0x11, 0, b'B', 0x11, 0]);
    // DHT: DC0 (12 symbols of length 4 -> cats 0..11) + AC0 (1 symbol 0x00 of length 1 -> EOB)
    let mut dht = Vec::new();
    dht.push(0x00);
    dht.extend_from_slice(&[0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    dht.extend(0u8..12);
    dht.push(0x10);
    dht.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    dht.push(0x00);
    jpg.extend_from_slice(&[0xFF, 0xC4]);
    jpg.extend_from_slice(&((dht.len() + 2) as u16).to_be_bytes());
    jpg.extend_from_slice(&dht);
    // SOS
    jpg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, b'R', 0, b'G', 0, b'B', 0, 0, 63, 0,
    ]);
    let mut bit_buf = 0u32;
    let mut bit_cnt = 0u32;
    let put_bits = |out: &mut Vec<u8>, buf: &mut u32, cnt: &mut u32, val: u32, nbits: u32| {
        for i in (0..nbits).rev() {
            *buf = (*buf << 1) | ((val >> i) & 1);
            *cnt += 1;
            if *cnt == 8 {
                let b = *buf as u8;
                out.push(b);
                if b == 0xFF {
                    out.push(0x00);
                }
                *buf = 0;
                *cnt = 0;
            }
        }
    };
    for dc in [72i32, 0, -64] {
        if dc == 0 {
            put_bits(&mut jpg, &mut bit_buf, &mut bit_cnt, 0, 4);
        } else {
            let mag = dc.unsigned_abs();
            let cat = 32 - mag.leading_zeros();
            put_bits(&mut jpg, &mut bit_buf, &mut bit_cnt, cat, 4);
            let bits = if dc > 0 {
                dc as u32
            } else {
                ((1i32 << cat) - 1 + dc) as u32
            };
            put_bits(&mut jpg, &mut bit_buf, &mut bit_cnt, bits, cat);
        }
        put_bits(&mut jpg, &mut bit_buf, &mut bit_cnt, 0, 1); // EOB
    }
    if bit_cnt > 0 {
        let rem = 8 - bit_cnt;
        put_bits(&mut jpg, &mut bit_buf, &mut bit_cnt, (1u32 << rem) - 1, rem);
    }
    jpg.extend_from_slice(&[0xFF, 0xD9]);

    let tmp = std::env::temp_dir().join("jpxl_e2e_adobe_rgb_vardct");
    let _ = std::fs::create_dir_all(&tmp);
    let jp = tmp.join("in.jpg");
    let jxl = tmp.join("out.jxl");
    let npy = tmp.join("out.npy");
    std::fs::write(&jp, &jpg).expect("write jpg");

    let status = std::process::Command::new(&cjxl_bin)
        .arg("--lossless_jpeg=1")
        .arg(&jp)
        .arg(&jxl)
        .status()
        .expect("run cjxl");
    assert!(status.success(), "cjxl --lossless_jpeg=1 failed");

    let jxl_bytes = std::fs::read(&jxl).expect("read jxl");
    let decoded = decode(&jxl_bytes, &Limits::default()).expect("decode Adobe RGB VarDCT");
    assert_eq!(
        (decoded.width, decoded.height, decoded.num_colour_channels),
        (8, 8, 3)
    );
    assert_eq!(decoded.planes[0].get(0, 0), 200);
    assert_eq!(decoded.planes[1].get(0, 0), 128);
    assert_eq!(decoded.planes[2].get(0, 0), 64);

    if djxl.supports(OutputFormat::Npy) {
        djxl.decode(&jxl, &npy, OutputFormat::Npy)
            .expect("djxl decode to npy");
        let reference = read_npy(&npy);
        let report = grade("adobe_rgb_vardct", &as_float_image(&decoded), &reference);
        assert_conforms("adobe_rgb_vardct", &report, 1e-4, 1e-4);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
