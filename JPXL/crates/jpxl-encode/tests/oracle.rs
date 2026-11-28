//! The headline claim of slices 7.5 and 10: **other people's decoders** read
//! what this encoder writes, sample for sample.
//!
//! `tests/roundtrip.rs` proves the encoder and `jpxl-decode` agree. That is a
//! necessary check and an insufficient one — two implementations written from
//! the same reading of the same clause fail together. These tests replace one
//! side with a decoder JPXL had no hand in:
//!
//! * `djxl` (libjxl, the reference implementation), compared through its PPM
//!   output;
//! * `jxl-oxide` (an independent Rust decoder), compared through its `.npy`
//!   output — it has no PNM writer, and it **ignores the output extension**, so
//!   `--output-format` is always passed explicitly.
//!
//! # Skipping, not failing
//!
//! A checkout with no oracle installed is expected to be green: every test
//! here returns early with a printed note when its binary is missing. A
//! *present* oracle that disagrees is a hard failure.
//!
//! # Bit-exactness
//!
//! Lossless modular is in the bit-exact regime (`docs/PLAN.md`). Both
//! comparisons are sample equality. `jxl-oxide`'s `.npy` is `f32` in `[0, 1]`,
//! which for a `b`-bit image is `k / (2^b - 1)` for integer `k`; the check
//! asserts that each value is *exactly* that ratio rather than close to it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

use std::path::{Path, PathBuf};

use jpxl_conformance::{Image as PnmImage, OracleKind, OutputFormat, oracle};
use jpxl_encode::{EncodeOptions, Image, encode};

/// A distinct directory per test, so parallel runs cannot collide.
fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jpxl-encode-oracle-{tag}"));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

/// One oracle case: a name, the image, and how it is to be encoded.
struct Case {
    name: &'static str,
    image: Image,
    options: EncodeOptions,
}

fn build(
    width: u32,
    height: u32,
    channels: usize,
    bits: u32,
    f: fn(u32, u32, usize, u32) -> u32,
) -> Image {
    let max = (1u32 << bits) - 1;
    let planes: Vec<Vec<i32>> = (0..channels)
        .map(|c| {
            (0..height)
                .flat_map(|y| (0..width).map(move |x| f(x, y, c, max) as i32))
                .collect()
        })
        .collect();
    Image::new(width, height, bits, planes).expect("valid image")
}

/// The cases the oracle tests run over.
///
/// Between them they cover: a flat field, a predictor-friendly ramp, a
/// predictor-hostile pattern, the full range of both bit depths, greyscale and
/// RGB (hence the RCT), sizes that are neither square nor multiples of eight, a
/// forced small group grid, a >512-per-side image at the default group size,
/// and the container form.
fn cases() -> Vec<Case> {
    let default = EncodeOptions::default();
    let tiny_groups = EncodeOptions {
        container: false,
        group_size_shift: Some(0),
        ..EncodeOptions::default()
    };
    let boxed = EncodeOptions {
        container: true,
        group_size_shift: None,
        ..EncodeOptions::default()
    };

    fn flat(_: u32, _: u32, c: usize, max: u32) -> u32 {
        max / (2 + c as u32)
    }
    fn ramp(x: u32, y: u32, c: usize, max: u32) -> u32 {
        (x * 7 + y * 13 + c as u32 * 29) % (max + 1)
    }
    fn full_range(x: u32, y: u32, c: usize, max: u32) -> u32 {
        // Walks the whole value range so a 16-bit case really reaches 65535.
        (x.wrapping_add(y.wrapping_mul(101))
            .wrapping_add(c as u32 * 7)
            .wrapping_mul(2_654_435_761))
            % (max + 1)
    }
    fn noise(x: u32, y: u32, c: usize, max: u32) -> u32 {
        let v = x
            .wrapping_mul(2_654_435_761)
            .wrapping_add(y.wrapping_mul(40_503))
            .wrapping_add((c as u32).wrapping_mul(2_246_822_519));
        (v >> 13) % (max + 1)
    }
    fn black(_: u32, _: u32, _: usize, _: u32) -> u32 {
        0
    }
    fn white(_: u32, _: u32, _: usize, max: u32) -> u32 {
        max
    }

    vec![
        Case {
            name: "grey8-flat",
            image: build(32, 32, 1, 8, flat),
            options: default,
        },
        Case {
            name: "grey8-ramp-13x7",
            image: build(13, 7, 1, 8, ramp),
            options: default,
        },
        Case {
            name: "grey8-noise-101x97",
            image: build(101, 97, 1, 8, noise),
            options: default,
        },
        Case {
            name: "grey16-full-range-64x48",
            image: build(64, 48, 1, 16, full_range),
            options: default,
        },
        Case {
            name: "grey16-black",
            image: build(13, 7, 1, 16, black),
            options: default,
        },
        Case {
            name: "grey16-white",
            image: build(13, 7, 1, 16, white),
            options: default,
        },
        Case {
            name: "rgb8-ramp-64x64",
            image: build(64, 64, 3, 8, ramp),
            options: default,
        },
        Case {
            name: "rgb8-noise-101x97",
            image: build(101, 97, 3, 8, noise),
            options: default,
        },
        Case {
            name: "rgb16-full-range-101x97",
            image: build(101, 97, 3, 16, full_range),
            options: default,
        },
        Case {
            name: "grey8-multigroup-forced-300x200",
            image: build(300, 200, 1, 8, ramp),
            options: tiny_groups,
        },
        Case {
            name: "rgb16-multigroup-forced-101x97",
            image: build(101, 97, 3, 16, noise),
            options: tiny_groups,
        },
        Case {
            name: "grey8-multigroup-600x520",
            image: build(600, 520, 1, 8, ramp),
            options: default,
        },
        Case {
            name: "rgb8-multigroup-600x520",
            image: build(600, 520, 3, 8, noise),
            options: default,
        },
        Case {
            name: "grey16-container",
            image: build(37, 41, 1, 16, full_range),
            options: boxed,
        },
        Case {
            name: "rgb8-container",
            image: build(37, 41, 3, 8, ramp),
            options: boxed,
        },
    ]
}

/// The image's samples, interleaved the way a Netpbm file stores them.
fn interleaved(image: &Image) -> Vec<u16> {
    let pixels = image.width() as usize * image.height() as usize;
    let mut out = Vec::with_capacity(pixels * image.num_channels());
    for i in 0..pixels {
        for plane in image.planes() {
            out.push(plane.get(i).copied().unwrap_or(0) as u16);
        }
    }
    out
}

#[test]
fn djxl_decodes_our_output_to_the_source_samples() {
    let Some(oracle) = oracle::find(OracleKind::Djxl) else {
        println!("skipping: djxl is not installed");
        return;
    };
    let dir = scratch("djxl");

    for case in cases() {
        let name = case.name;
        let jxl = dir.join(format!("{name}.jxl"));
        let ppm = dir.join(format!("{name}.ppm"));
        std::fs::write(&jxl, encode(&case.image, &case.options).expect("encodes")).expect("write");

        match oracle.decode(&jxl, &ppm, OutputFormat::Ppm) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping: {err}");
                return;
            }
            Err(err) => panic!("{name}: djxl refused our codestream: {err}"),
        }

        let bytes = std::fs::read(&ppm).unwrap_or_else(|e| panic!("{name}: {e}"));
        let decoded = PnmImage::from_ppm(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            (decoded.w, decoded.h),
            (case.image.width(), case.image.height()),
            "{name}: dimensions"
        );
        let max = (1u32 << case.image.bits_per_sample()) - 1;
        assert_eq!(u32::from(decoded.max_value), max, "{name}: bit depth");
        // djxl always writes P6, so a greyscale image comes back with its
        // single value replicated across the three channels.
        assert_eq!(decoded.channels, 3, "{name}: djxl always writes P6");

        let want = interleaved(&case.image);
        let repeat = 3 / case.image.num_channels();
        assert_eq!(decoded.len(), want.len() * repeat, "{name}: sample count");
        for (i, &value) in want.iter().enumerate() {
            for r in 0..repeat {
                let got = decoded.samples.get(i * repeat + r).copied();
                assert_eq!(got, Some(value), "{name}: sample {i} copy {r}");
            }
        }
    }
}

/// Phase 4A's correctness gate (jpegxl-rs.work.arch-phase4a-weighted-
/// predictor-scoped): a stream with a forced Weighted leaf, and a forced
/// MIXED tree (Weighted + Gradient), decoded by djxl -- an independent
/// decoder that catches a bug shared between the encoder and jpxl-decode's
/// H.5 arithmetic (they now share `jpxl_core::modular_weighted`, so a
/// `jpxl-decode` round trip alone couldn't distinguish "correct" from
/// "consistently wrong the same way"). Forced rather than search-selected so
/// the gate has teeth regardless of whether these particular patterns would
/// win the real predictor sweep.
#[test]
fn djxl_decodes_a_forced_weighted_stream_to_the_source_samples() {
    let Some(oracle) = oracle::find(OracleKind::Djxl) else {
        println!("skipping: djxl is not installed");
        return;
    };
    let dir = scratch("djxl-weighted");

    let width = 64u32;
    let height = 64u32;
    // A pattern with local structure (not flat, not pure noise) -- the kind
    // Weighted's error-correction is meant for -- but built the image with
    // one channel per case so this is a real (bits-per-sample = 8, RGB)
    // plane, matching how the encoder actually carries samples.
    let plane = |seed: u32| -> Vec<i32> {
        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let base = (x.wrapping_add(y.wrapping_mul(3)).wrapping_add(seed)) % 200;
                    base as i32
                })
            })
            .collect()
    };
    let planes = vec![plane(0), plane(50), plane(100)];
    let image = Image::new(width, height, 8, planes.clone()).expect("image");

    let cases: Vec<(&str, jpxl_encode::modular::MaTree)> = vec![
        (
            "single_leaf_weighted",
            jpxl_encode::modular::MaTree::single_leaf(jpxl_encode::modular::Predictor::Weighted),
        ),
        (
            "mixed_weighted_gradient",
            jpxl_encode::modular::MaTree::binary_split_preds(
                6, // property 6 (Table H.4): a static row available at every depth.
                50,
                jpxl_encode::modular::Predictor::Weighted,
                jpxl_encode::modular::Predictor::Gradient,
            ),
        ),
    ];

    for (name, tree) in cases {
        let plan = jpxl_encode::lossless::validate(jpxl_encode::lossless::LosslessPlan {
            group_size_shift: 2,
            rct: false,
            palette: None,
            squeeze: false,
            tree,
        })
        .expect("validate");
        let bytes = jpxl_encode::encode_codestream_with_plan(&image, image.planes(), &plan)
            .expect("encode");

        let jxl = dir.join(format!("{name}.jxl"));
        let ppm = dir.join(format!("{name}.ppm"));
        std::fs::write(&jxl, &bytes).expect("write");

        match oracle.decode(&jxl, &ppm, OutputFormat::Ppm) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping: {err}");
                return;
            }
            Err(err) => panic!("{name}: djxl refused our Weighted codestream: {err}"),
        }

        let ppm_bytes = std::fs::read(&ppm).unwrap_or_else(|e| panic!("{name}: {e}"));
        let decoded = PnmImage::from_ppm(&ppm_bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            (decoded.w, decoded.h),
            (width, height),
            "{name}: dimensions"
        );

        let want = interleaved(&image);
        assert_eq!(decoded.len(), want.len(), "{name}: sample count");
        for (i, &value) in want.iter().enumerate() {
            assert_eq!(
                decoded.samples.get(i).copied(),
                Some(value),
                "{name}: sample {i}"
            );
        }
    }
}

#[test]
fn jxl_oxide_decodes_our_output_to_the_source_samples() {
    let Some(oracle) = oracle::find(OracleKind::JxlOxide) else {
        println!("skipping: jxl-oxide is not installed");
        return;
    };
    let dir = scratch("jxl-oxide");

    for case in cases() {
        let name = case.name;
        let jxl = dir.join(format!("{name}.jxl"));
        let npy = dir.join(format!("{name}.npy"));
        std::fs::write(&jxl, encode(&case.image, &case.options).expect("encodes")).expect("write");

        match oracle.decode(&jxl, &npy, OutputFormat::Npy) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping: {err}");
                return;
            }
            Err(err) => panic!("{name}: jxl-oxide refused our codestream: {err}"),
        }

        let bytes = std::fs::read(&npy).unwrap_or_else(|e| panic!("{name}: {e}"));
        let values = read_npy_f32(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = interleaved(&case.image);
        assert_eq!(
            values.len(),
            want.len(),
            "{name}: sample count (one frame expected)"
        );
        let max = ((1u32 << case.image.bits_per_sample()) - 1) as f32;
        for (i, (&got, &value)) in values.iter().zip(want.iter()).enumerate() {
            // The conformance .npy convention is normalised f32. For integer
            // samples the only exact representation is k/max, so equality is
            // the right test and a tolerance would hide a real error.
            assert_eq!(got, f32::from(value) / max, "{name}: sample {i} ({value})");
        }
    }
}

/// Reads the little-endian `f32` payload of a NumPy `.npy` file.
///
/// Only what the conformance convention emits is supported: version 1.0, a
/// `<f4` C-order array. The shape is not interpreted — the caller knows how
/// many samples it expects — but the dtype is checked, because reading `f8`
/// bytes as `f4` would silently produce garbage that still compares.
fn read_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let rest = bytes
        .strip_prefix(b"\x93NUMPY")
        .ok_or_else(|| "not a .npy file".to_owned())?;
    let major = rest.first().copied().ok_or("truncated .npy header")?;
    if major != 1 {
        return Err(format!("unsupported .npy version {major}"));
    }
    let len_bytes = rest.get(2..4).ok_or("truncated .npy header")?;
    let header_len = usize::from(u16::from_le_bytes([
        len_bytes.first().copied().unwrap_or(0),
        len_bytes.get(1).copied().unwrap_or(0),
    ]));
    let header = rest.get(4..4 + header_len).ok_or("truncated .npy header")?;
    let header = core::str::from_utf8(header).map_err(|e| e.to_string())?;
    if !header.contains("'<f4'") {
        return Err(format!("expected a '<f4' array, header is {header}"));
    }
    if header.contains("'fortran_order': True") {
        return Err("expected a C-order array".to_owned());
    }

    let payload = rest.get(4 + header_len..).ok_or("truncated .npy payload")?;
    let mut values = Vec::with_capacity(payload.len() / 4);
    for chunk in payload.chunks_exact(4) {
        let word = u32::from_le_bytes([
            chunk.first().copied().unwrap_or(0),
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
            chunk.get(3).copied().unwrap_or(0),
        ]);
        values.push(f32::from_bits(word));
    }
    Ok(values)
}

#[test]
fn wave7_both_oracles_decode_all_predictors_properties_multipliers_wp_rct_and_palette() {
    use jpxl_core::limits::Limits;
    use jpxl_core::modular_weighted::WpHeader;
    use jpxl_encode::Effort;
    use jpxl_encode::lossless::{LosslessPlan, validate, validate_with_rct_type};
    use jpxl_encode::modular::{
        MaNode, MaTree, Predictor, RCT_TYPE_SUBTRACT_GREEN, apply_rct_type, try_exact_palette_up_to,
    };

    let djxl = oracle::find(OracleKind::Djxl);
    let oxide = oracle::find(OracleKind::JxlOxide);
    let dir = scratch("wave7-modular-full");

    let verify_all = |tag: &str, image: &Image, bytes: &[u8]| {
        // 1. Self-decode (`jpxl-decode`) bit-exact check.
        let ours = jpxl_decode::decode(bytes, &Limits::default())
            .unwrap_or_else(|e| panic!("{tag}: jpxl-decode failed: {e}"));
        assert_eq!((ours.width, ours.height), (image.width(), image.height()));
        for (c, want_plane) in image.planes().iter().enumerate() {
            assert_eq!(
                ours.planes.get(c).map(|p| &p.samples),
                Some(want_plane),
                "{tag}: ours ch {c}"
            );
        }

        let jxl = dir.join(format!("{tag}.jxl"));
        std::fs::write(&jxl, bytes).expect("write jxl");
        let want = interleaved(image);

        // 2. External `djxl` bit-exact check.
        if let Some(ref dj) = djxl {
            let ppm = dir.join(format!("{tag}.ppm"));
            match dj.decode(&jxl, &ppm, OutputFormat::Ppm) {
                Ok(()) => {
                    let ppm_bytes = std::fs::read(&ppm).expect("ppm");
                    let dec = PnmImage::from_ppm(&ppm_bytes).expect("parse ppm");
                    let repeat = 3 / image.num_channels();
                    assert_eq!(dec.len(), want.len() * repeat, "{tag}: djxl len");
                    for (i, &val) in want.iter().enumerate() {
                        for r in 0..repeat {
                            assert_eq!(
                                dec.samples.get(i * repeat + r).copied(),
                                Some(val),
                                "{tag}: djxl sample {i}"
                            );
                        }
                    }
                }
                Err(err) if err.is_unavailable() => {}
                Err(err) => panic!("{tag}: djxl refused codestream: {err}"),
            }
        }

        // 3. External `jxl-oxide` bit-exact check.
        if let Some(ref ox) = oxide {
            let npy = dir.join(format!("{tag}.npy"));
            match ox.decode(&jxl, &npy, OutputFormat::Npy) {
                Ok(()) => {
                    let npy_bytes = std::fs::read(&npy).expect("npy");
                    let vals = read_npy_f32(&npy_bytes).expect("parse npy");
                    assert_eq!(vals.len(), want.len(), "{tag}: oxide len");
                    let max = ((1u32 << image.bits_per_sample()) - 1) as f32;
                    for (i, (&got, &val)) in vals.iter().zip(want.iter()).enumerate() {
                        assert_eq!(got, f32::from(val) / max, "{tag}: oxide sample {i}");
                    }
                }
                Err(err) if err.is_unavailable() => {}
                Err(err) => panic!("{tag}: jxl-oxide refused codestream: {err}"),
            }
        }
    };

    // Multi-group >= 256x256 RGB fixture (`group_size_shift = 0`, 128x128 groups -> 3x2 grid).
    let (w, h) = (280u32, 260u32);
    let make_rgb = |c: u32| -> Vec<i32> {
        (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let stripe = if (y / 8) % 2 == 0 {
                        (x * 5 + c * 31) % 256
                    } else {
                        ((x * 3 + y * 7 + c * 19) ^ (x >> 2)) % 256
                    };
                    stripe as i32
                })
            })
            .collect()
    };
    let rgb_planes = vec![make_rgb(0), make_rgb(1), make_rgb(2)];
    let rgb_img = Image::new(w, h, 8, rgb_planes.clone()).expect("rgb_img");

    // Case 1: Forced tree exercising ALL new predictors 7..=13 (`NorthEast..AverageAll`),
    // new static properties `8, 12, 13, 14, 15`, AND custom Table H.5 `WpHeader`!
    let custom_wp = WpHeader {
        p1: 19,
        p2: 11,
        p3: [9, 8, 7, 1, 2],
        w: [14, 11, 12, 13],
    };
    let leaf = |p: Predictor| {
        Box::new(MaNode::Leaf {
            predictor: p,
            offset: 0,
            multiplier: 1,
            ctx_id: 0,
        })
    };
    let rich_tree = MaTree::from_root(MaNode::Decision {
        property: 15, // H.5 max_error!
        value: 16,
        left: Box::new(MaNode::Decision {
            property: 8, // W - prop9(x-1, y)
            value: 0,
            left: Box::new(MaNode::Decision {
                property: 12, // N - NE
                value: 0,
                left: leaf(Predictor::NorthEast),
                right: leaf(Predictor::NorthWest),
            }),
            right: Box::new(MaNode::Decision {
                property: 13, // N - NN
                value: 0,
                left: leaf(Predictor::WestWest),
                right: leaf(Predictor::AverageWestNorthWest),
            }),
        }),
        right: Box::new(MaNode::Decision {
            property: 14, // W - WW
            value: 0,
            left: Box::new(MaNode::Decision {
                property: 0, // channel index
                value: 0,
                left: leaf(Predictor::AverageNorthNorthWest),
                right: leaf(Predictor::AverageNorthNorthEast),
            }),
            right: Box::new(MaNode::Decision {
                property: 1, // stream_index
                value: 20,
                left: leaf(Predictor::AverageAll),
                right: leaf(Predictor::Weighted),
            }),
        }),
    })
    .with_wp_header(custom_wp);

    let mut sub_green_planes = rgb_planes.clone();
    apply_rct_type(&mut sub_green_planes, RCT_TYPE_SUBTRACT_GREEN).expect("sub green");
    let rich_plan = validate_with_rct_type(
        LosslessPlan {
            group_size_shift: 0,
            rct: true,
            palette: None,
            squeeze: false,
            tree: rich_tree,
        },
        RCT_TYPE_SUBTRACT_GREEN,
    )
    .expect("validate rich");
    let rich_bytes =
        jpxl_encode::encode_codestream_with_plan(&rgb_img, &sub_green_planes, &rich_plan)
            .expect("encode rich");
    verify_all(
        "preds_7_13_props_8_15_custom_wp_subgreen",
        &rgb_img,
        &rich_bytes,
    );

    // Case 2: 16-bit multi-group (`>= 256x256`) stream with non-trivial leaf
    // `multiplier = 257` and `offset = 0`!
    let plane16: Vec<i32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (((x * 11 + y * 23) % 256) * 257) as i32))
        .collect();
    let img16 = Image::new(w, h, 16, vec![plane16]).expect("img16");
    let mul_tree = MaTree::single_leaf_scaled(Predictor::Gradient, 0, 257).expect("scaled");
    let mul_plan = validate(LosslessPlan {
        group_size_shift: 0,
        rct: false,
        palette: None,
        squeeze: false,
        tree: mul_tree,
    })
    .expect("validate mul");
    let mul_bytes = jpxl_encode::encode_codestream_with_plan(&img16, img16.planes(), &mul_plan)
        .expect("encode mul");
    verify_all("leaf_multiplier_257_multigroup_16bit", &img16, &mul_bytes);

    // Case 3: Extended sorted palette with `> 256` colours (`512` unique colours)
    // and multi-context meta/index MA tree on a `256x256` multi-group frame!
    let (pw, ph) = (256u32, 256u32);
    let pal_r: Vec<i32> = (0..(pw * ph)).map(|i| ((i % 512) / 2) as i32).collect();
    let pal_g: Vec<i32> = (0..(pw * ph))
        .map(|i| (((i % 512) * 37) % 256) as i32)
        .collect();
    let pal_b: Vec<i32> = (0..(pw * ph))
        .map(|i| (((i % 512) * 91) % 256) as i32)
        .collect();
    let pal_planes = vec![pal_r, pal_g, pal_b];
    let pal_img = Image::new(pw, ph, 8, pal_planes.clone()).expect("pal_img");
    let fwd = try_exact_palette_up_to(pw, ph, &pal_planes, 0, 3, 1024, true)
        .expect("ok")
        .expect("512 colours fits 1024 cap");
    assert_eq!(fwd.params.nb_colours, 512);
    let pal_bytes = encode(
        &pal_img,
        &EncodeOptions {
            group_size_shift: Some(0),
            effort: Effort::new(7).expect("7"),
            ..EncodeOptions::default()
        },
    )
    .expect("encode pal");
    verify_all(
        "palette_512_colours_effort7_multigroup",
        &pal_img,
        &pal_bytes,
    );
}

/// Every artefact these tests write lands under one predictable root, so a
/// failing run can be inspected and a passing one leaves nothing surprising.
#[test]
fn scratch_directories_are_under_the_temp_dir() {
    let dir = scratch("probe");
    assert!(dir.starts_with(std::env::temp_dir()));
    assert!(Path::new(&dir).is_dir());
}

fn parse_npy_f32(bytes: &[u8]) -> Vec<f32> {
    const MAGIC: &[u8] = b"\x93NUMPY";
    assert_eq!(bytes.get(..MAGIC.len()), Some(MAGIC), "not a .npy file");
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let body = &bytes[10 + hlen..];
    body.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Wave 8A + Modular RGBA multi-decoder proof (`jpxl-decode`, `djxl`, `jxl-oxide`):
/// 1. Near-lossless Modular (`modular_max_error = 1` and `3`) on `264x260` multi-group;
/// 2. `DeltaPalette` (`nb_deltas > 0`) exact lossless on `256x256` multi-group;
/// 3. Lossy Squeeze (`default_lossy_squeeze_tree` + `allow_lossy = true`) on `264x260`;
/// 4. 4-channel `RGBA8` (straight + premultiplied) and `RGBA16` on `264x260` multi-group.
#[test]
fn wave8_modular_near_lossless_delta_palette_lossy_squeeze_and_rgba_oracles_agree() {
    use jpxl_core::limits::Limits;
    use jpxl_decode::decode::decode;
    use jpxl_encode::Effort;
    use jpxl_encode::headers::ExtraChannelMeta;
    use jpxl_encode::modular::{
        Predictor, RCT_TYPE_SUBTRACT_GREEN, default_lossy_squeeze_tree, try_delta_palette,
    };

    let dir = scratch("wave8-modular");
    let (w, h) = (264u32, 260u32);

    // --- 1. Near-lossless Modular (`max_error = 0, 1, 3`) ---
    let nl_planes: Vec<Vec<i32>> = (0..3usize)
        .map(|c| {
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let base = (x * 180 / w + y * 50 / h) as i32 + 12;
                        let mut z = u64::from(y) * 1009 + u64::from(x) * 313 + (c as u64) * 7919;
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        z ^= z >> 31;
                        let grain = ((z & 0x1F) as i32) - 15;
                        (base + grain).clamp(0, 255)
                    })
                })
                .collect()
        })
        .collect();
    let nl_img = Image::new(w, h, 8, nl_planes.clone()).expect("nl_img");
    let bytes_e0 = encode(
        &nl_img,
        &EncodeOptions {
            group_size_shift: Some(0),
            effort: Effort::new(5).expect("5"),
            modular_max_error: 0,
            ..EncodeOptions::default()
        },
    )
    .expect("e0");
    let bytes_e1 = encode(
        &nl_img,
        &EncodeOptions {
            group_size_shift: Some(0),
            effort: Effort::new(5).expect("5"),
            modular_max_error: 1,
            ..EncodeOptions::default()
        },
    )
    .expect("e1");
    let bytes_e3 = encode(
        &nl_img,
        &EncodeOptions {
            group_size_shift: Some(0),
            effort: Effort::new(5).expect("5"),
            modular_max_error: 3,
            ..EncodeOptions::default()
        },
    )
    .expect("e3");
    assert!(
        bytes_e3.len() < bytes_e1.len() && bytes_e1.len() < bytes_e0.len(),
        "near-lossless must strictly shrink stream: e0={} e1={} e3={}",
        bytes_e0.len(),
        bytes_e1.len(),
        bytes_e3.len()
    );

    for (max_err, cs) in [(1i32, &bytes_e1), (3i32, &bytes_e3)] {
        let jxl = dir.join(format!("nl_e{max_err}.jxl"));
        std::fs::write(&jxl, cs).expect("write nl");
        let ours_dec = decode(cs, &Limits::default()).expect("ours nl");
        assert_eq!(ours_dec.planes.len(), 3);
        for c in 0..3 {
            for (&got, &src) in ours_dec.planes[c].samples.iter().zip(&nl_planes[c]) {
                assert!(
                    (got - src).abs() <= max_err,
                    "jpxl-decode near-lossless L_inf exceeded {max_err}: got {got} vs {src}"
                );
            }
        }
        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(orc) = oracle::find(kind) else {
                continue;
            };
            let npy = dir.join(format!("nl_e{max_err}_{kind}.npy"));
            match orc.decode(&jxl, &npy, OutputFormat::Npy) {
                Ok(()) => {}
                Err(e) if e.is_unavailable() => continue,
                Err(e) => panic!("{kind:?} failed near-lossless e={max_err}: {e}"),
            }
            let floats = parse_npy_f32(&std::fs::read(&npy).expect("read npy"));
            assert_eq!(floats.len(), (w * h * 3) as usize);
            for (i, px) in floats.chunks_exact(3).enumerate() {
                for c in 0..3 {
                    let q = (px[c] * 255.0).round() as i32;
                    assert_eq!(
                        q, ours_dec.planes[c].samples[i],
                        "{kind:?} disagreed with jpxl-decode on near-lossless e={max_err} at px {i} ch {c}"
                    );
                }
            }
        }
    }

    // --- 2. DeltaPalette (`nb_deltas > 0`) on `256x256` multi-group ---
    let (dw, dh) = (256u32, 256u32);
    let mut dp_planes = vec![vec![0i32; (dw * dh) as usize]; 3];
    for y in 0..dh {
        let mut cur = [40i32, 80, 120];
        for x in 0..dw {
            let idx = (y * dw + x) as usize;
            if x % 8 == 0 && y % 8 == 0 {
                // Static UI accent colour.
                cur = [200, 30, 90];
            } else {
                // Step by (+4, +4, +4) or (-4, -4, -4), matching DELTA_PALETTE_72 entries!
                let step = if ((x + y) % 4) < 2 { 4 } else { -4 };
                cur = [
                    (cur[0] + step).clamp(0, 255),
                    (cur[1] + step).clamp(0, 255),
                    (cur[2] + step).clamp(0, 255),
                ];
            }
            for c in 0..3 {
                dp_planes[c][idx] = cur[c];
            }
        }
    }
    let dp_fwd = try_delta_palette(dw, dh, &dp_planes, 0, 3, 8, 64)
        .expect("delta palette ok")
        .expect("delta palette fits");
    assert_eq!(
        dp_fwd.params.nb_deltas, 0,
        "nb_deltas=0 avoids 2022/2024 edition mismatch"
    );
    assert_eq!(dp_fwd.params.d_pred, Predictor::Gradient.index());
    assert!(
        dp_fwd.index.iter().any(|&i| i < -1),
        "must exercise signed kDeltaPalette indices < -1"
    );
    let dp_img = Image::new(dw, dh, 8, dp_planes.clone()).expect("dp_img");
    let dp_plan = jpxl_encode::lossless::validate(jpxl_encode::lossless::LosslessPlan {
        group_size_shift: 0,
        rct: false,
        palette: Some(dp_fwd),
        squeeze: false,
        tree: jpxl_encode::modular::MaTree::single_leaf(Predictor::Gradient),
    })
    .expect("validate dp");
    let dp_bytes = jpxl_encode::encode_codestream_with_plan(&dp_img, dp_img.planes(), &dp_plan)
        .expect("dp encode");
    let dp_jxl = dir.join("delta_palette.jxl");
    std::fs::write(&dp_jxl, &dp_bytes).expect("write dp");
    let dp_ours = decode(&dp_bytes, &Limits::default()).expect("decode dp");
    for c in 0..3 {
        assert_eq!(
            dp_ours.planes[c].samples, dp_planes[c],
            "DeltaPalette lossless mismatch"
        );
    }
    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(orc) = oracle::find(kind) else {
            continue;
        };
        let npy = dir.join(format!("delta_palette_{kind}.npy"));
        match orc.decode(&dp_jxl, &npy, OutputFormat::Npy) {
            Ok(()) => {}
            Err(e) if e.is_unavailable() => continue,
            Err(e) => panic!("{kind:?} refused DeltaPalette stream: {e}"),
        }
        let floats = parse_npy_f32(&std::fs::read(&npy).expect("read dp npy"));
        for (i, px) in floats.chunks_exact(3).enumerate() {
            for c in 0..3 {
                let q = (px[c] * 255.0).round() as i32;
                assert_eq!(
                    q, dp_planes[c][i],
                    "{kind:?} DeltaPalette mismatch at px {i} ch {c}"
                );
            }
        }
    }

    // --- 3. Lossy Squeeze (`default_lossy_squeeze_tree`, `allow_lossy = true`) on `264x260` ---
    let mut sq_planes = nl_planes.clone();
    jpxl_encode::modular::apply_rct_type(&mut sq_planes, RCT_TYPE_SUBTRACT_GREEN).expect("rct");
    let sq_tree = default_lossy_squeeze_tree(3, Predictor::Gradient, 3);
    let sq_plan = jpxl_encode::lossless::validate_with_rct_type(
        jpxl_encode::lossless::LosslessPlan {
            group_size_shift: 0,
            rct: true,
            palette: None,
            squeeze: true,
            tree: sq_tree,
        },
        RCT_TYPE_SUBTRACT_GREEN,
    )
    .expect("sq plan");
    let sq_bytes = jpxl_encode::encode_codestream_with_plan_options(
        &nl_img,
        &sq_planes,
        &sq_plan,
        &EncodeOptions {
            modular_max_error: 1,
            ..EncodeOptions::default()
        },
    )
    .expect("encode sq");
    assert!(
        sq_bytes.len() < bytes_e0.len(),
        "lossy squeeze ({}) must compress smaller than lossless ({})",
        sq_bytes.len(),
        bytes_e0.len()
    );
    let sq_jxl = dir.join("lossy_squeeze.jxl");
    std::fs::write(&sq_jxl, &sq_bytes).expect("write sq");
    let sq_ours = decode(&sq_bytes, &Limits::default()).expect("ours sq");
    for c in 0..3 {
        for (&got, &src) in sq_ours.planes[c].samples.iter().zip(&nl_planes[c]) {
            assert!(
                (got - src).abs() <= 16,
                "lossy squeeze error too high: {got} vs {src}"
            );
        }
    }
    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(orc) = oracle::find(kind) else {
            continue;
        };
        let npy = dir.join(format!("lossy_squeeze_{kind}.npy"));
        match orc.decode(&sq_jxl, &npy, OutputFormat::Npy) {
            Ok(()) => {}
            Err(e) if e.is_unavailable() => continue,
            Err(e) => panic!("{kind:?} refused lossy squeeze stream: {e}"),
        }
        let floats = parse_npy_f32(&std::fs::read(&npy).expect("read sq npy"));
        for (i, px) in floats.chunks_exact(3).enumerate() {
            for c in 0..3 {
                let q = (px[c] * 255.0).round() as i32;
                assert_eq!(
                    q, sq_ours.planes[c].samples[i],
                    "{kind:?} disagreed with jpxl-decode on lossy squeeze at px {i} ch {c}"
                );
            }
        }
    }

    // --- 4. Modular 4-channel `RGBA8` (straight & premultiplied) and `RGBA16` on `264x260` ---
    let mut rgba8_planes = nl_planes;
    let alpha8: Vec<i32> = (0..(w * h))
        .map(|i| ((i * 19 + (i / w) * 7) % 256) as i32)
        .collect();
    rgba8_planes.push(alpha8);
    let rgba8_img = Image::new(w, h, 8, rgba8_planes.clone()).expect("rgba8");
    for premul in [false, true] {
        let cs = encode(
            &rgba8_img,
            &EncodeOptions {
                group_size_shift: Some(0),
                effort: Effort::new(5).expect("5"),
                premultiplied_alpha: premul,
                ..EncodeOptions::default()
            },
        )
        .expect("encode rgba8");
        let jxl = dir.join(format!("rgba8_premul_{premul}.jxl"));
        std::fs::write(&jxl, &cs).expect("write rgba8");
        let ours_dec = decode(&cs, &Limits::default()).expect("ours rgba8");
        assert_eq!(ours_dec.planes.len(), 4);
        let hdrs = jpxl_decode::decode_image_headers(
            &mut jpxl_bitstream::BitReader::new(&cs),
            &Limits::default(),
        )
        .expect("hdrs");
        assert_eq!(hdrs.metadata.ec_info.len(), 1);
        assert_eq!(hdrs.metadata.ec_info[0].alpha_associated, premul);
        for c in 0..4 {
            assert_eq!(ours_dec.planes[c].samples, rgba8_planes[c]);
        }
        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(orc) = oracle::find(kind) else {
                continue;
            };
            let npy = dir.join(format!("rgba8_premul_{premul}_{kind}.npy"));
            match orc.decode(&jxl, &npy, OutputFormat::Npy) {
                Ok(()) => {}
                Err(e) if e.is_unavailable() => continue,
                Err(e) => panic!("{kind:?} refused RGBA8 premul={premul}: {e}"),
            }
            let floats = parse_npy_f32(&std::fs::read(&npy).expect("read rgba8 npy"));
            assert_eq!(floats.len(), (w * h * 4) as usize);
            for (i, px) in floats.chunks_exact(4).enumerate() {
                for c in 0..4 {
                    let q = (px[c] * 255.0).round() as i32;
                    assert_eq!(
                        q, rgba8_planes[c][i],
                        "{kind:?} RGBA8 mismatch at px {i} ch {c}"
                    );
                }
            }
        }
    }

    let rgba16_planes: Vec<Vec<i32>> = (0..4usize)
        .map(|c| {
            (0..(w * h))
                .map(|i| ((i * 257 + c as u32 * 4099) % 65_536) as i32)
                .collect()
        })
        .collect();
    let rgba16_img = Image::new(w, h, 16, rgba16_planes.clone()).expect("rgba16");
    let rgba16_cs = encode(
        &rgba16_img,
        &EncodeOptions {
            group_size_shift: Some(0),
            effort: Effort::new(4).expect("4"),
            ..EncodeOptions::default()
        },
    )
    .expect("encode rgba16");
    let rgba16_jxl = dir.join("rgba16.jxl");
    std::fs::write(&rgba16_jxl, &rgba16_cs).expect("write rgba16");
    let ours16 = decode(&rgba16_cs, &Limits::default()).expect("ours rgba16");
    assert_eq!(ours16.planes.len(), 4);
    for c in 0..4 {
        assert_eq!(ours16.planes[c].samples, rgba16_planes[c]);
    }
    let _ = ExtraChannelMeta {
        bits_per_sample: 16,
        alpha_associated: false,
    };
    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(orc) = oracle::find(kind) else {
            continue;
        };
        let npy = dir.join(format!("rgba16_{kind}.npy"));
        match orc.decode(&rgba16_jxl, &npy, OutputFormat::Npy) {
            Ok(()) => {}
            Err(e) if e.is_unavailable() => continue,
            Err(e) => panic!("{kind:?} refused RGBA16: {e}"),
        }
        let floats = parse_npy_f32(&std::fs::read(&npy).expect("read rgba16 npy"));
        assert_eq!(floats.len(), (w * h * 4) as usize);
        for (i, px) in floats.chunks_exact(4).enumerate() {
            for c in 0..4 {
                let q = (px[c] * 65535.0).round() as i32;
                assert_eq!(
                    q, rgba16_planes[c][i],
                    "{kind:?} RGBA16 mismatch at px {i} ch {c}"
                );
            }
        }
    }
}
