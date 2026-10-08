//! LF-only previews: 1/8 resolution without touching any HF section.
//!
//! [`decode_lf`] shares the LF stage (LfGlobal, LfGroups, I.5.2 smoothing)
//! with the full VarDCT path and finishes the gathered LF planes directly.
//! These tests pin the contract: eighth geometry, pixels that track the full
//! decode's means, multi-LF-group gather, the `kUseLfFrame` source branch,
//! and typed `Unsupported` (never wrong pixels) for everything LF cannot
//! represent, so callers fall back to full decode plus a downsample.

use std::path::{Path, PathBuf};

use jpxl_core::limits::Limits;
use jpxl_decode::{DecodedImage, decode, decode_lf};

fn handmade(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/handmade")
        .join(name)
}

fn read_fixture(name: &str) -> Vec<u8> {
    std::fs::read(handmade(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Per-channel means of the float planes, for LF-vs-full tracking.
fn channel_means(image: &DecodedImage) -> Vec<f32> {
    image
        .float_planes
        .as_ref()
        .expect("VarDCT decodes carry float planes")
        .iter()
        .take(image.num_colour_channels)
        .map(|plane| {
            assert!(!plane.samples.is_empty());
            assert!(plane.samples.iter().all(|v| v.is_finite()), "no NaN/Inf");
            plane.samples.iter().sum::<f32>() / plane.samples.len() as f32
        })
        .collect()
}

#[test]
fn lf_first_light_is_one_pixel() {
    // 8x8 lossy: one varblock, one group, one section; the LF image is 1x1.
    // Loose on purpose (like the e2e first-light rung): this fixture uses
    // cjxl defaults with gaborish and EPF on, and LF skips Annex J by
    // design, so a single block's means can differ by ~0.1. Tight tracking
    // is pinned on nofilters fixtures below.
    let bytes = read_fixture("04_gradient_8x8_lossy.jxl");
    let full = decode(&bytes, &Limits::default()).expect("full decode");
    let lf = decode_lf(&bytes, &Limits::default()).expect("LF decode");
    assert_eq!((lf.width, lf.height), (1, 1));
    assert_eq!(lf.num_colour_channels, 3);
    for (lf_mean, full_mean) in channel_means(&lf).iter().zip(channel_means(&full)) {
        assert!(
            (lf_mean - full_mean).abs() < 0.2,
            "LF mean {lf_mean} ballparks full mean {full_mean}"
        );
    }
}

#[test]
fn lf_tracks_full_decode_means_at_eighth_size() {
    // Smooth gradient: LF DC per block tracks the full image closely.
    let bytes = read_fixture("61_vardct_gradient_128x128_nofilters_d1.jxl");
    let full = decode(&bytes, &Limits::default()).expect("full decode");
    assert_eq!((full.width, full.height), (128, 128));
    let lf = decode_lf(&bytes, &Limits::default()).expect("LF decode");
    assert_eq!((lf.width, lf.height), (16, 16));
    assert_eq!(lf.num_colour_channels, full.num_colour_channels);
    for (lf_mean, full_mean) in channel_means(&lf).iter().zip(channel_means(&full)) {
        assert!(
            (lf_mean - full_mean).abs() < 0.05,
            "LF mean {lf_mean} tracks full mean {full_mean}"
        );
    }
}

#[test]
fn lf_gathers_across_lf_groups() {
    // 128x2176: the only handmade fixture with more than one LF group, so
    // the only one that can see gather/smoothing scoped wrongly.
    let bytes = read_fixture("64_vardct_lfgroupseam_rgb_128x2176_nofilters_d6.jxl");
    let lf = decode_lf(&bytes, &Limits::default()).expect("LF decode");
    assert_eq!((lf.width, lf.height), (16, 272));
    let means = channel_means(&lf);
    assert!(means.iter().all(|m| m.is_finite()), "{means:?}");
}

#[test]
fn lf_reads_back_lf_frame_sources() {
    // kUseLfFrame: no LfQuant row; samples come from the LF frame slot.
    let bytes = read_fixture("72_lfframe_gray_128x128_nofilters.jxl");
    let lf = decode_lf(&bytes, &Limits::default()).expect("LF decode");
    assert_eq!((lf.width, lf.height), (16, 16));
    assert_eq!(lf.num_colour_channels, 1);
}

#[test]
fn lf_refuses_modular_for_fallback() {
    let bytes = read_fixture("03_gradient_8x8_lossless.jxl");
    let err = decode_lf(&bytes, &Limits::default()).expect_err("modular has no LF");
    let message = err.to_string();
    assert!(
        message.contains("VarDCT"),
        "typed, not wrong pixels: {message}"
    );
}

#[test]
fn lf_refuses_extra_channels_for_fallback() {
    // Alpha rides the pass groups' modular data, which LF skips.
    let bytes = read_fixture("82_alpha_vardct_rgba_64x64_nofilters.jxl");
    let err = decode_lf(&bytes, &Limits::default()).expect_err("alpha has no LF");
    let message = err.to_string();
    assert!(
        message.contains("extra channels"),
        "typed, not wrong pixels: {message}"
    );
}
