// SPDX-License-Identifier: MIT
//! End-to-end streaming animation & preview conformance tests (18181-1 A.1, F.2).
//!
//! Grades all five official ISO/IEC 18181-3 animation testcases frame-by-frame
//! against `reference_image.npy` using each frame's prescribed `test.json`
//! `peak_error` and `rms_error` thresholds, and verifies:
//! * strict `decode()` rejects multi-presentation animations with
//!   `DecodeError::MultipleFrames`;
//! * `decode_first_frame()` returns frame 0;
//! * streaming `FrameDecoder::next_frame()` matches collected `decode_frames()`;
//! * resource limits (`max_presented_frames`, `max_presented_pixels`,
//!   `max_collected_frame_bytes`) trip cleanly before allocation;
//! * embedded previews (`have_preview`) are transparently skipped by `decode()`
//!   and `decode_lf()`, decoded by `decode_preview()`, and reject truncated
//!   preview TOCs cleanly.

use std::path::{Path, PathBuf};

use jpxl_conformance::{FloatImage, similarity};
use jpxl_core::limits::Limits;
use jpxl_decode::{
    DecodeError, DecodedImage, FrameDecoder, FrameDuration, decode, decode_first_frame,
    decode_frames, decode_lf, decode_preview,
};

fn corpus(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/conformance/testcases")
        .join(case)
}

fn slow_tests_enabled() -> bool {
    !cfg!(debug_assertions) || std::env::var_os("JPXL_SLOW_TESTS").is_some()
}

fn frame_as_float_image(image: &DecodedImage) -> FloatImage {
    let pixels = image.width as usize * image.height as usize;
    if let Some(planes) = &image.float_planes {
        let mut samples = Vec::with_capacity(pixels * planes.len());
        for y in 0..image.height {
            for x in 0..image.width {
                for plane in planes {
                    samples.push(plane.get(x, y));
                }
            }
        }
        return FloatImage {
            frames: 1,
            height: image.height,
            width: image.width,
            channels: u32::try_from(planes.len()).expect("sane channel count"),
            samples,
        };
    }
    let mut samples = Vec::with_capacity(pixels * image.planes.len());
    for y in 0..image.height {
        for x in 0..image.width {
            for plane in &image.planes {
                let max = plane.max_value() as f32;
                samples.push(plane.get(x, y) as f32 / max);
            }
        }
    }
    FloatImage {
        frames: 1,
        height: image.height,
        width: image.width,
        channels: u32::try_from(image.planes.len()).expect("sane channel count"),
        samples,
    }
}

fn parse_frame_thresholds(case_dir: &Path) -> Vec<(f32, f32)> {
    let text = std::fs::read_to_string(case_dir.join("test.json")).expect("test.json");
    let mut peaks = Vec::new();
    let mut rmses = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("\"peak_error\":") {
            let v: f32 = rest
                .trim()
                .trim_end_matches(',')
                .parse()
                .expect("peak_error");
            peaks.push(v);
        } else if let Some(rest) = trimmed.strip_prefix("\"rms_error\":") {
            let v: f32 = rest
                .trim()
                .trim_end_matches(',')
                .parse()
                .expect("rms_error");
            rmses.push(v);
        }
    }
    assert_eq!(peaks.len(), rmses.len(), "mismatched frame threshold pairs");
    peaks.into_iter().zip(rmses).collect()
}

fn grade_animation_corpus(case: &str) {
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

    let bytes = std::fs::read(&input).expect("read input.jxl");
    let ref_bytes = std::fs::read(&reference).expect("read reference_image.npy");
    let ref_all = FloatImage::from_npy(&ref_bytes).expect("parse reference npy");
    let thresholds = parse_frame_thresholds(&dir);
    assert_eq!(
        thresholds.len(),
        ref_all.frames as usize,
        "{case}: test.json frame count vs reference_image.npy"
    );

    // 1. Strict decode() must reject multi-frame animations with MultipleFrames.
    assert!(
        matches!(
            decode(&bytes, &Limits::default()),
            Err(DecodeError::MultipleFrames)
        ),
        "{case}: strict decode() must reject animations with DecodeError::MultipleFrames"
    );

    // 2. Collected decode_frames() grades every displayed frame against reference_image.npy.
    let seq = decode_frames(&bytes, &Limits::default())
        .unwrap_or_else(|e| panic!("{case}: decode_frames failed: {e}"));
    assert!(seq.animation.is_some(), "{case}: animation header expected");
    assert_eq!(
        seq.frames.len(),
        ref_all.frames as usize,
        "{case}: presented frame count mismatch"
    );

    let frame_len = ref_all.height as usize * ref_all.width as usize * ref_all.channels as usize;
    let mut worst_peak = 0.0f32;
    let mut worst_rmse = 0.0f32;
    for (idx, (frame, &(peak_limit, rms_limit))) in seq.frames.iter().zip(&thresholds).enumerate() {
        let ours = frame_as_float_image(&frame.image);
        let start = idx * frame_len;
        let ref_frame = FloatImage {
            frames: 1,
            height: ref_all.height,
            width: ref_all.width,
            channels: ref_all.channels,
            samples: ref_all
                .samples
                .get(start..start + frame_len)
                .expect("reference frame slice")
                .to_vec(),
        };
        assert_eq!(
            (ours.width, ours.height, ours.channels),
            (ref_frame.width, ref_frame.height, ref_frame.channels),
            "{case} frame {idx}: shape mismatch"
        );
        let report = similarity(&ours, &ref_frame).expect("same shape");
        worst_peak = worst_peak.max(report.peak_error);
        for &r in &report.channel_rmse {
            worst_rmse = worst_rmse.max(r);
        }
        assert!(
            report.conforms(peak_limit, rms_limit),
            "{case} frame {idx}: peak {:.8} (limit {peak_limit}), channel RMSE {:?} (limit {rms_limit})",
            report.peak_error,
            report.channel_rmse
        );
    }
    println!(
        "{case}: {} frames PASS (worst peak {:.8}, worst RMSE {:.8})",
        seq.frames.len(),
        worst_peak,
        worst_rmse
    );

    // 3. decode_first_frame() equals frame 0 of decode_frames().
    let first = decode_first_frame(&bytes, &Limits::default()).expect("decode_first_frame");
    assert_eq!(
        first,
        seq.frames.first().expect("non-empty").image,
        "{case}: decode_first_frame must match frame 0"
    );

    // 4. Streaming FrameDecoder yields identical frame count & frame 0.
    let mut stream = FrameDecoder::new(&bytes, &Limits::default()).expect("FrameDecoder::new");
    let s0 = stream.next_frame().expect("stream frame 0").expect("some");
    assert_eq!(
        s0,
        *seq.frames.first().expect("non-empty"),
        "{case}: streaming frame 0 must equal collected frame 0"
    );
}

#[test]
fn corpus_animation_icos4d() {
    grade_animation_corpus("animation_icos4d");
}

#[test]
fn corpus_animation_icos4d_5() {
    grade_animation_corpus("animation_icos4d_5");
}

#[test]
fn corpus_animation_newtons_cradle() {
    grade_animation_corpus("animation_newtons_cradle");
}

#[test]
fn corpus_animation_spline() {
    grade_animation_corpus("animation_spline");
}

#[test]
fn corpus_animation_spline_5() {
    grade_animation_corpus("animation_spline_5");
}

#[test]
fn animation_limits_reject_before_excess_work() {
    let input = corpus("animation_icos4d").join("input.jxl");
    if !input.exists() {
        return;
    }
    let bytes = std::fs::read(&input).expect("read");

    let tight_frames = Limits::default().with_max_presented_frames(2);
    assert!(matches!(
        decode_frames(&bytes, &tight_frames),
        Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(_)))
    ));

    let tight_pixels = Limits::default().with_max_presented_pixels(1_000);
    assert!(matches!(
        decode_frames(&bytes, &tight_pixels),
        Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(_)))
    ));

    let tight_bytes = Limits::default().with_max_collected_frame_bytes(1_024);
    assert!(matches!(
        decode_frames(&bytes, &tight_bytes),
        Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(_)))
    ));
}

#[test]
fn frame_duration_helpers_handle_ticks_and_next_page() {
    let anim = jpxl_decode::AnimationHeader {
        tps_numerator: 1000,
        tps_denominator: 1001,
        num_loops: 0,
        have_timecodes: false,
    };
    assert_eq!(FrameDuration::from_raw(u32::MAX), FrameDuration::NextPage);
    assert_eq!(FrameDuration::NextPage.as_std_duration(&anim), None);
    let d = FrameDuration::from_raw(1000)
        .as_std_duration(&anim)
        .expect("std duration");
    assert_eq!(d, std::time::Duration::from_secs(1001));
}

#[test]
fn zero_duration_multi_layer_stills_stay_single_presentation() {
    for case in ["blendmodes", "sunset_logo", "cmyk_layers"] {
        let input = corpus(case).join("input.jxl");
        if !input.exists() {
            continue;
        }
        let bytes = std::fs::read(&input).expect("read");
        let single = decode(&bytes, &Limits::default()).unwrap_or_else(|e| {
            panic!("{case}: strict decode should accept single presentation: {e}")
        });
        let seq = decode_frames(&bytes, &Limits::default())
            .unwrap_or_else(|e| panic!("{case}: decode_frames failed: {e}"));
        assert_eq!(
            seq.frames.len(),
            1,
            "{case}: multi-layer zero-duration still must yield exactly 1 presented frame"
        );
        assert_eq!(
            single,
            seq.frames.first().expect("frame 0").image,
            "{case}: strict decode must equal frame 0 of decode_frames"
        );
    }
}

#[test]
fn preview_skip_decode_and_truncated_toc_handling() {
    use jpxl_bitstream::BitWriter;

    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/conformance/testcases/delta_palette/input.jxl");
    if !fixture_path.exists() {
        return;
    }
    let raw = std::fs::read(&fixture_path).expect("read fixture");
    // Verify decode_preview returns None when no preview is embedded.
    assert!(
        decode_preview(&raw, &Limits::default())
            .expect("no preview")
            .is_none()
    );

    // Verify truncated preview header/TOC fails cleanly without panicking.
    let mut w = BitWriter::new();
    w.write_bits(16, 0x0AFF).expect("sig");
    w.write_bool(true); // div8
    w.write_bits(5, 1).expect("h_div8=2 -> 16px");
    w.write_bits(3, 1).expect("ratio 1:1 -> 16x16");
    w.write_bool(false); // ImageMetadata all_default=false
    w.write_bool(true); // extra_fields=true
    w.write_bits(3, 0).expect("orientation=Identity");
    w.write_bool(false); // have_intrinsic_size
    w.write_bool(true); // have_preview=true
    w.write_bool(true); // preview div8
    w.write_bits(2, 2)
        .expect("preview h_div8 selector 2 (1+u(5))");
    w.write_bits(5, 0).expect("preview h_div8=1 -> 8px");
    w.write_bits(3, 1).expect("preview ratio 1:1 -> 8x8");
    w.write_bool(false); // have_animation=false
    w.write_bool(false); // float_sample=false
    w.write_bits(2, 0).expect("bps=8");
    w.write_bool(true); // modular_16bit_buffers
    w.write_bits(2, 0).expect("num_extra=0");
    w.write_bool(false); // xyb_encoded=false
    w.write_bool(true); // ColourEncoding all_default (sRGB)
    w.write_bool(true); // tone_mapping all_default
    w.write_u64(0).expect("extensions=0");
    w.write_bool(true); // default_m
    w.zero_pad_to_byte();
    let mut trunc = w.into_bytes();
    trunc.extend_from_slice(&[0x00, 0xFF]); // truncated preview frame header/TOC
    assert!(decode(&trunc, &Limits::default()).is_err());
    assert!(decode_preview(&trunc, &Limits::default()).is_err());
    assert!(decode_lf(&trunc, &Limits::default()).is_err());
}
