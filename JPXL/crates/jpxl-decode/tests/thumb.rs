//! Thumbnail fast path: fit math, premultiplied FIR downscale, and the
//! full-decode-once entry point (`crate::thumb`, feature `thumb`).
//!
//! The resize kernel is display output, not conformance output, so these tests
//! pin dimensions, buffer shape and alpha handling — not exact filter taps.
//! The one exactness claim is the no-bleed rule: a transparent pixel's colour
//! bytes must never tint an opaque neighbour.
#![cfg(feature = "thumb")]

use std::path::{Path, PathBuf};

use jpxl_core::limits::Limits;
use jpxl_decode::decode::{DecodedImage, Plane};
use jpxl_decode::thumb::{
    ThumbAlpha, decode_thumb, decoded_to_rgba_thumb, fit_box, fit_thumb, resize_rgba_thumb,
};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("manifest dir has two ancestors")
        .join("tests")
        .join("fixtures")
        .join("handmade")
}

#[test]
fn fit_never_upscales_and_preserves_aspect() {
    // Already fits: unchanged, both square and box bounds.
    assert_eq!(fit_thumb(96, 64, 512), (96, 64));
    assert_eq!(fit_box(96, 64, 512, 512), (96, 64));
    assert_eq!(fit_box(800, 450, 800, 600), (800, 450));
    // Long edge binds, floor keeps the result inside the bound.
    assert_eq!(fit_thumb(600, 520, 30), (30, 26));
    assert_eq!(fit_thumb(520, 600, 30), (26, 30));
    // Non-square box: the tighter axis binds.
    assert_eq!(fit_box(1920, 1080, 800, 600), (800, 450));
    assert_eq!(fit_box(1080, 1920, 800, 600), (337, 600));
    // Degenerate bounds clamp to 1, never to 0 or an upscale.
    assert_eq!(fit_thumb(4, 4, 0), (1, 1));
    assert_eq!(fit_box(4, 4, 0, 0), (1, 1));
    let (w, h) = fit_thumb(4000, 3000, 512);
    assert_eq!((w, h), (512, 384));
}

#[test]
fn rgba_thumb_downscales_with_premultiplied_alpha() {
    // 4×2: opaque red left half, transparent lime-garbage right half. Box
    // keeps exact coverage: the left output pixel sees only opaque red, the
    // right only transparent pixels (whose colour un-premultiplies to 0).
    let mut rgba = Vec::new();
    for _ in 0..2 {
        rgba.extend_from_slice(&[255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0]);
    }
    let thumb = resize_rgba_thumb(&rgba, 4, 2, 2).expect("downscale");
    assert_eq!((thumb.width, thumb.height), (2, 1));
    assert_eq!(thumb.rgba, vec![255, 0, 0, 255, 0, 0, 0, 0]);
    // 2×1 → 1×1: half coverage. RGB stays pure red (no green bleed) and the
    // mean alpha 127.5 rounds half-up to 128 — one LSB above the scalar
    // loops' integer truncation (127), the only value change this filter
    // makes versus the code it replaces.
    let half = vec![255, 0, 0, 255, 0, 255, 0, 0];
    let thumb = resize_rgba_thumb(&half, 2, 1, 1).expect("downscale");
    assert_eq!(thumb.rgba, vec![255, 0, 0, 128]);
}

#[test]
fn rgba_thumb_solid_colours_survive_and_small_is_untouched() {
    let solid = vec![0x11u8, 0x22, 0x33, 0xFF].repeat(16);
    let thumb = resize_rgba_thumb(&solid, 4, 4, 2).expect("downscale");
    assert_eq!((thumb.width, thumb.height), (2, 2));
    assert!(
        thumb
            .rgba
            .chunks_exact(4)
            .all(|p| p == [0x11, 0x22, 0x33, 0xFF])
    );
    // Never upscale: an already-fitting source comes back byte-identical.
    let thumb = resize_rgba_thumb(&solid, 4, 4, 512).expect("fits");
    assert_eq!((thumb.width, thumb.height), (4, 4));
    assert_eq!(thumb.rgba, solid);
}

#[test]
fn decoded_planes_to_thumb_size_and_content() {
    let plane = |samples: Vec<i32>| Plane {
        width: 4,
        height: 4,
        bits_per_sample: 8,
        samples,
    };
    // Solid red + opaque alpha.
    let image = DecodedImage {
        width: 4,
        height: 4,
        planes: vec![plane(vec![255; 16]), plane(vec![0; 16]), plane(vec![0; 16])],
        num_colour_channels: 3,
        icc_profile: None,
        float_planes: None,
        colour_encoding: jpxl_decode::ColourEncoding::default(),
        tone_mapping: jpxl_decode::ToneMapping::default(),
    };
    let thumb = decoded_to_rgba_thumb(&image, None, 2).expect("thumb");
    assert_eq!((thumb.width, thumb.height), (2, 2));
    assert!(thumb.rgba.chunks_exact(4).all(|p| p == [255, 0, 0, 255]));
    // Left opaque / right transparent alpha: left column stays pure red.
    let mut alpha = vec![255i32; 16];
    for row in 0..4 {
        alpha[row * 4 + 2] = 0;
        alpha[row * 4 + 3] = 0;
    }
    let image = DecodedImage {
        width: 4,
        height: 4,
        planes: vec![
            plane(vec![255; 16]),
            plane(vec![0; 16]),
            plane(vec![0; 16]),
            plane(alpha),
        ],
        num_colour_channels: 3,
        icc_profile: None,
        float_planes: None,
        colour_encoding: jpxl_decode::ColourEncoding::default(),
        tone_mapping: jpxl_decode::ToneMapping::default(),
    };
    let spec = ThumbAlpha {
        extra_index: 0,
        premultiplied: false,
    };
    let thumb = decoded_to_rgba_thumb(&image, Some(spec), 2).expect("thumb");
    assert_eq!((thumb.width, thumb.height), (2, 2));
    // Left column fully covered red, right column fully transparent.
    assert_eq!(
        thumb.rgba,
        vec![255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 0]
    );
}

#[test]
fn thumb_rejects_bad_shapes() {
    assert!(resize_rgba_thumb(&[0u8; 12], 0, 3, 2).is_err());
    assert!(resize_rgba_thumb(&[0u8; 12], 2, 2, 2).is_err());
    let image = DecodedImage {
        width: 2,
        height: 2,
        planes: vec![],
        num_colour_channels: 2,
        icc_profile: None,
        float_planes: None,
        colour_encoding: jpxl_decode::ColourEncoding::default(),
        tone_mapping: jpxl_decode::ToneMapping::default(),
    };
    assert!(decoded_to_rgba_thumb(&image, None, 2).is_err());
}

#[test]
fn decode_thumb_matches_full_decode_content() {
    let data = std::fs::read(fixture_dir().join("03_gradient_8x8_lossless.jxl")).expect("fixture");
    let limits = Limits::default();
    // Full-size request: same pixels as a manual full decode + conversion.
    let full = jpxl_decode::decode(&data, &limits).expect("full decode");
    assert_eq!((full.width, full.height), (8, 8));
    let via_thumb = decode_thumb(&data, &limits, 512).expect("thumb at full size");
    let via_manual = decoded_to_rgba_thumb(&full, None, 512).expect("manual conversion");
    assert_eq!((via_thumb.width, via_thumb.height), (8, 8));
    assert_eq!(via_thumb, via_manual);
    // Real content flows through: a gradient is not a flat field.
    assert!(
        via_thumb
            .rgba
            .chunks_exact(4)
            .any(|p| p != &via_thumb.rgba[0..4])
    );
    // Reduced request: dimensions shrink, aspect holds.
    let small = decode_thumb(&data, &limits, 4).expect("reduced thumb");
    assert_eq!((small.width, small.height), (4, 4));
    assert_eq!(small.rgba.len(), 64);
}

#[test]
fn decode_thumb_routes_big_vardct_through_lf() {
    use jpxl_decode::thumb::decode_thumb_detailed;
    // 128x2176 multi-LF-group VarDCT: the LF grid (16x272) resolves a
    // 512-edge request, so provenance reports the reduced path.
    let data =
        std::fs::read(fixture_dir().join("64_vardct_lfgroupseam_rgb_128x2176_nofilters_d6.jxl"))
            .expect("fixture");
    let (thumb, provenance) = decode_thumb_detailed(&data, &Limits::default(), 512).expect("thumb");
    assert!(provenance.reduced, "LF should serve this request");
    assert_eq!((thumb.width, thumb.height), (16, 272));
    assert_eq!(thumb.rgba.len(), 16 * 272 * 4);
    // Real content flows through, not a flat field.
    let first = thumb.rgba.chunks_exact(4).next().unwrap_or_default();
    assert!(thumb.rgba.chunks_exact(4).any(|p| p != first));
}

#[test]
fn decode_thumb_stays_full_for_modular_and_alpha() {
    use jpxl_decode::thumb::decode_thumb_detailed;
    // Modular stills have no LF image: honest full decode, labelled so.
    let data =
        std::fs::read(fixture_dir().join("09_modular_rgb_64x64_lossless.jxl")).expect("fixture");
    let (thumb, provenance) = decode_thumb_detailed(&data, &Limits::default(), 512).expect("thumb");
    assert!(!provenance.reduced, "modular stays on the full path");
    assert_eq!((thumb.width, thumb.height), (64, 64));
    // Alpha rides the pass groups LF skips: full path, alpha preserved.
    let data = std::fs::read(fixture_dir().join("82_alpha_vardct_rgba_64x64_nofilters.jxl"))
        .expect("fixture");
    let (thumb, provenance) = decode_thumb_detailed(&data, &Limits::default(), 512).expect("thumb");
    assert!(!provenance.reduced, "alpha stays on the full path");
    assert_eq!((thumb.width, thumb.height), (64, 64));
    assert!(
        thumb
            .rgba
            .chunks_exact(4)
            .any(|p| p.get(3).is_some_and(|alpha| *alpha != 255)),
        "alpha survives the full-path thumbnail"
    );
}
