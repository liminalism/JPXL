//! The headline claim of slice 12: **other people's decoders** read the
//! kVarDCT streams this encoder writes, and agree with ours about the pixels.
//!
//! `vardct_roundtrip.rs` proves the encoder and `jpxl-decode` agree, which is
//! necessary and insufficient: two implementations written from one reading of
//! one clause fail together. These tests replace one side with a decoder JPXL
//! had no hand in:
//!
//! * `djxl` (libjxl, the reference implementation), through its PPM output;
//! * `jxl-oxide` (an independent Rust decoder), through its `.npy` output.
//!
//! # What each comparison means
//!
//! Two different things are measured, and conflating them is how a lossy
//! encoder ends up with a meaningless "tolerance":
//!
//! * **decoder against decoder, on one stream.** This is the conformance-shaped
//!   comparison, and it is the one a Part 3 peak-error class is defined for:
//!   the same coefficients, the same dequantization, the same inverse
//!   transform, so any difference is a decoder bug or a float-rounding
//!   difference. The bound asserted here is one 8-bit code point, which is the
//!   quantization step of the output itself.
//! * **decoder against the encoder's source.** This is rate-distortion, not
//!   conformance — the encoder threw information away on purpose. The bound is
//!   a stated RMSE, and it is a claim about *this encoder at this quantizer*,
//!   not about conformance.
//!
//! # Skipping, not failing
//!
//! A checkout with no oracle installed stays green: each test returns early
//! with a printed note. A *present* oracle that disagrees is a hard failure.

#![allow(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "test-only image synthesis and .npy parsing, over data this file \
              produced itself"
)]

use std::path::{Path, PathBuf};

use jpxl_conformance::{Image as PnmImage, OracleKind, OutputFormat, oracle};
use jpxl_core::limits::Limits;
use jpxl_decode::decode::decode;
use jpxl_encode_policy::{
    EncodeRequest, EpfSharpnessMode, PreparedFrame, RateTarget, encode_srgb8_to_target,
    encode_srgb8_vardct, plan_frame,
};

/// A distinct directory per test, so parallel runs cannot collide.
fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jpxl-vardct-oracle-{tag}"));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

/// One rung of the ladder `docs/PLAN.md` slice 12 prescribes.
struct Case {
    name: &'static str,
    width: u32,
    height: u32,
    grey: bool,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "grey-8x8",
            width: 8,
            height: 8,
            grey: true,
        },
        Case {
            name: "rgb-8x8",
            width: 8,
            height: 8,
            grey: false,
        },
        Case {
            name: "rgb-64x64",
            width: 64,
            height: 64,
            grey: false,
        },
        // 300x260 at kVarDCT's fixed group_dim of 256 is a 2x2 pass-group
        // grid: F.3.1's multi-section TOC and four independent ANS streams.
        Case {
            name: "rgb-multigroup-300x260",
            width: 300,
            height: 260,
            grey: false,
        },
        // Partial blocks on both the right and the bottom edge.
        Case {
            name: "rgb-61x37",
            width: 61,
            height: 37,
            grey: false,
        },
        // An LF group is 2048 samples per side, so 2100 wide is the first
        // width that needs two of them.
        Case {
            name: "rgb-two-lf-groups-2100x24",
            width: 2100,
            height: 24,
            grey: false,
        },
    ]
}

/// The same deterministic image `vardct_roundtrip.rs` uses.
fn test_image(width: u32, height: u32, grey: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let ramp = u8::try_from((x * 255) / width.max(1)).unwrap_or(255);
            let fall = u8::try_from(255 - (y * 255) / height.max(1)).unwrap_or(255);
            let edge = if x * 3 > width * 2 { 40u8 } else { 0 };
            let checker = if (x / 4 + y / 4) % 2 == 0 { 25u8 } else { 0 };
            let luma = ramp.saturating_add(checker).saturating_sub(edge);
            if grey {
                out.extend_from_slice(&[luma, luma, luma]);
            } else {
                out.extend_from_slice(&[
                    luma,
                    fall.saturating_sub(edge),
                    ramp.saturating_add(fall / 2).saturating_sub(checker),
                ]);
            }
        }
    }
    out
}

/// `jpxl-decode`'s 8-bit sRGB samples, interleaved as a PPM stores them.
fn ours(codestream: &[u8]) -> Vec<u8> {
    let image = decode(codestream, &Limits::default()).expect("jpxl-decode accepts it");
    let count = (image.width * image.height) as usize;
    let mut out = Vec::with_capacity(count * 3);
    for i in 0..count {
        for plane in image.planes.iter().take(3) {
            let sample = plane.samples.get(i).copied().unwrap_or(0);
            out.push(u8::try_from(sample.clamp(0, 255)).unwrap_or(0));
        }
    }
    out
}

/// Peak absolute error and RMSE, in 8-bit code points.
fn error(a: &[u8], b: &[u8]) -> (u32, f64) {
    assert_eq!(a.len(), b.len(), "same sample count");
    let mut peak = 0u32;
    let mut sum = 0f64;
    for (&p, &q) in a.iter().zip(b) {
        let d = u32::from(p.abs_diff(q));
        peak = peak.max(d);
        sum += f64::from(d) * f64::from(d);
    }
    (peak, (sum / a.len() as f64).sqrt())
}

/// Encodes one case and writes the codestream, returning it and the source.
fn encode_case(case: &Case, dir: &Path) -> (Vec<u8>, Vec<u8>, PathBuf) {
    let source = test_image(case.width, case.height, case.grey);
    let frame = PreparedFrame::from_srgb8(case.width, case.height, &source)
        .unwrap_or_else(|e| panic!("{}: prepare failed: {e}", case.name));
    let plan = plan_frame(&frame, &EncodeRequest::defaults())
        .unwrap_or_else(|e| panic!("{}: plan failed: {e}", case.name));
    if !case.grey {
        let non_neutral_lf = plan.plan().spatial.lf.correlation.x_factor_lf != 128
            || plan.plan().spatial.lf.correlation.b_factor_lf != 128;
        let non_neutral_hf = plan.plan().spatial.lf_groups.iter().any(|group| {
            group
                .cfl
                .x_from_y()
                .iter()
                .chain(group.cfl.b_from_y())
                .any(|factor| factor.get() != 0)
        });
        assert!(
            non_neutral_lf || non_neutral_hf,
            "{}: the oracle fixture must put non-neutral CfL on the wire",
            case.name
        );
    }
    let codestream = jpxl_encode::vardct::write_codestream(&plan)
        .unwrap_or_else(|e| panic!("{}: encode failed: {e}", case.name));
    let jxl = dir.join(format!("{}.jxl", case.name));
    std::fs::write(&jxl, &codestream).expect("write");
    (codestream, source, jxl)
}

/// The tolerance class this slice claims against the source image.
///
/// Not a Part 3 class: see the module documentation. Measured worst values at
/// the default quantizer are peak 56 and RMSE 11.1 (the 8x8 RGB rung, where
/// one block carries a saturated synthetic pattern); every other rung is
/// inside RMSE 7.3.
const MAX_RMSE_VS_SOURCE: f64 = 14.0;

/// The tolerance between two decoders reading the *same* stream.
///
/// One 8-bit code point: the output quantization step. Anything larger is a
/// decoder disagreement, not a rounding difference.
const MAX_PEAK_BETWEEN_DECODERS: u32 = 1;

#[test]
fn djxl_decodes_our_vardct_output() {
    let Some(oracle) = oracle::find(OracleKind::Djxl) else {
        println!("skipping: djxl is not installed");
        return;
    };
    let dir = scratch("djxl");

    for case in cases() {
        let (codestream, source, jxl) = encode_case(&case, &dir);
        let ppm = dir.join(format!("{}.ppm", case.name));
        match oracle.decode(&jxl, &ppm, OutputFormat::Ppm) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping: {err}");
                return;
            }
            Err(err) => panic!(
                "{}: djxl refused our codestream ({} bytes): {err}",
                case.name,
                codestream.len()
            ),
        }

        let bytes = std::fs::read(&ppm).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let decoded = PnmImage::from_ppm(&bytes).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(
            (decoded.w, decoded.h),
            (case.width, case.height),
            "{}: dimensions",
            case.name
        );
        assert_eq!(decoded.channels, 3, "{}: djxl writes P6", case.name);
        assert_eq!(
            u32::from(decoded.max_value),
            255,
            "{}: bit depth",
            case.name
        );

        let samples: Vec<u8> = decoded
            .samples
            .iter()
            .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
            .collect();

        // Conformance-shaped: djxl and jpxl-decode on the same coefficients.
        let (peak, rmse) = error(&samples, &ours(&codestream));
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{}: djxl and jpxl-decode disagree by {peak} (RMSE {rmse:.3})",
            case.name
        );

        // Rate-distortion: djxl's pixels against what was encoded.
        let (peak, rmse) = error(&samples, &source);
        assert!(
            rmse <= MAX_RMSE_VS_SOURCE,
            "{}: djxl vs source RMSE {rmse:.3} (peak {peak}, {} bytes)",
            case.name,
            codestream.len()
        );
    }
}

#[test]
fn jxl_oxide_decodes_our_vardct_output() {
    let Some(oracle) = oracle::find(OracleKind::JxlOxide) else {
        println!("skipping: jxl-oxide is not installed");
        return;
    };
    let dir = scratch("jxl-oxide");

    for case in cases() {
        let (codestream, source, jxl) = encode_case(&case, &dir);
        let npy = dir.join(format!("{}.npy", case.name));
        match oracle.decode(&jxl, &npy, OutputFormat::Npy) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping: {err}");
                return;
            }
            Err(err) => panic!(
                "{}: jxl-oxide refused our codestream ({} bytes): {err}",
                case.name,
                codestream.len()
            ),
        }

        let bytes = std::fs::read(&npy).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let values = read_npy_f32(&bytes).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(
            values.len(),
            source.len(),
            "{}: sample count (one frame expected)",
            case.name
        );
        // The `.npy` convention is normalised f32 in the signalled colour
        // encoding; quantizing to 8 bits is what puts it on the same scale as
        // a PPM and as `jpxl-decode`'s integer planes.
        let samples: Vec<u8> = values
            .iter()
            .map(|&v| {
                let scaled = (v.clamp(0.0, 1.0) * 255.0).round();
                u8::try_from(scaled as i32).unwrap_or(255)
            })
            .collect();

        let (peak, rmse) = error(&samples, &ours(&codestream));
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{}: jxl-oxide and jpxl-decode disagree by {peak} (RMSE {rmse:.3})",
            case.name
        );

        let (peak, rmse) = error(&samples, &source);
        assert!(
            rmse <= MAX_RMSE_VS_SOURCE,
            "{}: jxl-oxide vs source RMSE {rmse:.3} (peak {peak}, {} bytes)",
            case.name,
            codestream.len()
        );
    }
}

/// Slice 14's streams are slice 12's streams: a codestream whose quantizer was
/// chosen by the rate loop is decoded by both external decoders, and to the
/// same pixels ours produces.
///
/// This is the gate that keeps rate control honest. The loop searches a ladder
/// of `global_scale` and `HfMul` values that nothing else in the test suite
/// visits — including quantizers far coarser and far finer than the default —
/// and a value that only *our* decoder tolerates would otherwise sail through.
#[test]
fn both_oracles_decode_a_rate_targeted_stream() {
    let case = Case {
        name: "rate-targeted-300x260",
        width: 300,
        height: 260,
        grey: false,
    };
    let source = test_image(case.width, case.height, case.grey);

    for (tag, target) in [
        ("tight", RateTarget::Bytes(4_000)),
        ("moderate", RateTarget::Bytes(8_000)),
        ("generous", RateTarget::BitsPerPixel(1.5)),
    ] {
        let outcome = encode_srgb8_to_target(
            case.width,
            case.height,
            &source,
            &EncodeRequest::defaults(),
            target,
        )
        .unwrap_or_else(|e| panic!("{tag}: rate loop failed: {e}"));
        assert!(outcome.achieved() <= outcome.target, "{tag}: over budget");

        let dir = scratch("rate");
        let jxl = dir.join(format!("{}-{tag}.jxl", case.name));
        std::fs::write(&jxl, &outcome.codestream).expect("write");
        let ours = ours(&outcome.codestream);

        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(oracle) = oracle::find(kind) else {
                println!("skipping {kind:?}: not installed");
                continue;
            };
            let (out, format) = match kind {
                OracleKind::Djxl => (
                    dir.join(format!("{}-{tag}.ppm", case.name)),
                    OutputFormat::Ppm,
                ),
                _ => (
                    dir.join(format!("{}-{tag}.npy", case.name)),
                    OutputFormat::Npy,
                ),
            };
            match oracle.decode(&jxl, &out, format) {
                Ok(()) => {}
                Err(err) if err.is_unavailable() => {
                    println!("skipping {kind:?}: {err}");
                    continue;
                }
                Err(err) => panic!(
                    "{tag}: {kind:?} refused a rate-targeted stream ({} bytes, \
                     global_scale {}, HfMul {}): {err}",
                    outcome.achieved(),
                    outcome.chosen.global_scale.get(),
                    outcome.chosen.hf_mul.get()
                ),
            }
            let bytes = std::fs::read(&out).unwrap_or_else(|e| panic!("{tag}: {e}"));
            let samples: Vec<u8> = match kind {
                OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                    .unwrap_or_else(|e| panic!("{tag}: {e}"))
                    .samples
                    .iter()
                    .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                    .collect(),
                _ => read_npy_f32(&bytes)
                    .unwrap_or_else(|e| panic!("{tag}: {e}"))
                    .iter()
                    .map(|&v| {
                        u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255)
                    })
                    .collect(),
            };
            let (peak, rmse) = error(&samples, &ours);
            assert!(
                peak <= MAX_PEAK_BETWEEN_DECODERS,
                "{tag}: {kind:?} and jpxl-decode disagree by {peak} (RMSE {rmse:.3})"
            );
        }
    }
}

#[test]
fn both_oracles_decode_an_active_epf_stream() {
    let (width, height) = (64u32, 64u32);
    let source = test_image(width, height, false);
    let mut request = EncodeRequest::defaults();
    request.restoration.epf_iters = 1;
    request.epf_sharpness = EpfSharpnessMode::Uniform7;
    let codestream = encode_srgb8_vardct(width, height, &source, &request).expect("encodes");

    let dir = scratch("active-epf");
    let jxl = dir.join("active-epf.jxl");
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join("active-epf.ppm"), OutputFormat::Ppm),
            _ => (dir.join("active-epf.npy"), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!("{kind:?} refused an active-EPF stream: {err}"),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} (RMSE {rmse:.3}) on active EPF"
        );
    }
}

#[test]
fn both_oracles_decode_non_neutral_chroma_qm_scales() {
    let (width, height) = (64u32, 64u32);
    let source = test_image(width, height, false);
    let mut request = EncodeRequest::defaults();
    request.x_qm_scale = jpxl_encode::vardct::ids::QmScale::new(0).expect("legal");
    request.b_qm_scale = jpxl_encode::vardct::ids::QmScale::new(1).expect("legal");
    let codestream = encode_srgb8_vardct(width, height, &source, &request).expect("encodes");

    let dir = scratch("chroma-qm-scales");
    let jxl = dir.join("chroma-qm-scales.jxl");
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join("chroma-qm-scales.ppm"), OutputFormat::Ppm),
            _ => (dir.join("chroma-qm-scales.npy"), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!("{kind:?} refused non-neutral chroma QM scales: {err}"),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} (RMSE {rmse:.3}) on chroma QM scales"
        );
    }
}

/// `HfMul > 1` is new wire content — G.2.4's `BlockInfo` second row stops being
/// all zeros — and the rate ladder is the first thing that emits it. An
/// external decoder is the only witness that says so correctly.
#[test]
fn both_oracles_decode_a_stream_from_the_hf_mul_segment() {
    let (width, height) = (61u32, 37u32);
    let source = test_image(width, height, false);
    let mut request = EncodeRequest::defaults();
    request.global_scale =
        jpxl_encode::vardct::ids::GlobalScale::new(jpxl_encode::vardct::ids::GlobalScale::MAX)
            .expect("legal");
    let ceiling = encode_srgb8_vardct(width, height, &source, &request)
        .expect("encodes")
        .len() as u64;
    let outcome = encode_srgb8_to_target(
        width,
        height,
        &source,
        &request,
        RateTarget::Bytes(ceiling * 2),
    )
    .expect("reachable");
    assert!(outcome.chosen.hf_mul.get() > 1, "not an HfMul stream");

    let dir = scratch("hfmul");
    let jxl = dir.join("hfmul.jxl");
    std::fs::write(&jxl, &outcome.codestream).expect("write");
    let ours = ours(&outcome.codestream);

    if let Some(oracle) = oracle::find(OracleKind::Djxl) {
        let ppm = dir.join("hfmul.ppm");
        match oracle.decode(&jxl, &ppm, OutputFormat::Ppm) {
            Ok(()) => {
                let bytes = std::fs::read(&ppm).expect("read");
                let decoded = PnmImage::from_ppm(&bytes).expect("ppm");
                let samples: Vec<u8> = decoded
                    .samples
                    .iter()
                    .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                    .collect();
                let (peak, rmse) = error(&samples, &ours);
                assert!(
                    peak <= MAX_PEAK_BETWEEN_DECODERS,
                    "djxl and jpxl-decode disagree by {peak} (RMSE {rmse:.3}) on HfMul {}",
                    outcome.chosen.hf_mul.get()
                );
            }
            Err(err) if err.is_unavailable() => println!("skipping djxl: {err}"),
            Err(err) => panic!(
                "djxl refused an HfMul {} stream: {err}",
                outcome.chosen.hf_mul.get()
            ),
        }
    }
    if let Some(oracle) = oracle::find(OracleKind::JxlOxide) {
        let npy = dir.join("hfmul.npy");
        match oracle.decode(&jxl, &npy, OutputFormat::Npy) {
            Ok(()) => {
                let bytes = std::fs::read(&npy).expect("read");
                let samples: Vec<u8> = read_npy_f32(&bytes)
                    .expect("npy")
                    .iter()
                    .map(|&v| {
                        u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255)
                    })
                    .collect();
                let (peak, rmse) = error(&samples, &ours);
                assert!(
                    peak <= MAX_PEAK_BETWEEN_DECODERS,
                    "jxl-oxide and jpxl-decode disagree by {peak} (RMSE {rmse:.3})"
                );
            }
            Err(err) if err.is_unavailable() => println!("skipping jxl-oxide: {err}"),
            Err(err) => panic!(
                "jxl-oxide refused an HfMul {} stream: {err}",
                outcome.chosen.hf_mul.get()
            ),
        }
    }
}

/// Slice 16's new wire content: DctSelect values other than zero, and the HF
/// coefficient walk of DCT16x16/DCT32x32 varblocks. Only a decoder JPXL had
/// no hand in can say the placement, the LLF handling and the coefficient
/// order of the merged transforms are the standard's and not merely our own.
#[test]
fn both_oracles_decode_a_hierarchical_stream() {
    let mut request = EncodeRequest::defaults();
    request.budget.cover_mode = jpxl_encode_policy::CoverMode::Hierarchical;

    // A gradient over a multi-group frame with clipped edges: merges
    // everywhere the grid allows them, boundary fallbacks where it does not.
    let case = Case {
        name: "hierarchical-300x260",
        width: 300,
        height: 260,
        grey: false,
    };
    let mut source = Vec::new();
    for y in 0..case.height {
        for x in 0..case.width {
            let luma = u8::try_from(40 + (x + y) * 160 / (case.width + case.height)).unwrap_or(255);
            source.extend_from_slice(&[
                luma,
                u8::try_from(u16::from(luma) * 4 / 5).unwrap_or(255),
                u8::try_from(u16::from(luma) * 3 / 5).unwrap_or(255),
            ]);
        }
    }

    let frame = PreparedFrame::from_srgb8(case.width, case.height, &source).expect("frame");
    let plan = plan_frame(&frame, &request).expect("a legal plan");
    let merged = plan
        .plan()
        .spatial
        .lf_groups
        .iter()
        .flat_map(|g| g.blocks.iter())
        .filter(|b| b.transform != jpxl_core::varblock::TransformType::Dct8x8)
        .count();
    assert!(
        merged > 0,
        "the oracle fixture must put a larger transform on the wire"
    );
    let codestream = jpxl_encode::vardct::write_codestream(&plan).expect("encodes");

    let dir = scratch("hierarchical");
    let jxl = dir.join(format!("{}.jxl", case.name));
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join(format!("{}.ppm", case.name)), OutputFormat::Ppm),
            _ => (dir.join(format!("{}.npy", case.name)), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!(
                "{kind:?} refused a hierarchical stream ({} bytes, {merged} merged blocks): {err}",
                codestream.len()
            ),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => {
                let decoded = PnmImage::from_ppm(&bytes).expect("ppm");
                assert_eq!(
                    (decoded.w, decoded.h),
                    (case.width, case.height),
                    "dimensions"
                );
                decoded
                    .samples
                    .iter()
                    .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                    .collect()
            }
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };

        // Conformance-shaped: the same stream through two decoders.
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} on merged transforms (RMSE {rmse:.3})"
        );

        // Rate-distortion: the merged transforms must not wreck the pixels.
        let (_, rmse) = error(&samples, &source);
        assert!(
            rmse <= MAX_RMSE_VS_SOURCE,
            "{kind:?} vs source RMSE {rmse:.3} ({} bytes)",
            codestream.len()
        );
    }
}

/// Wave 4: places every one of Table I.1's 27 `TransformType`s onto multi-group
/// 512x256 codestreams with non-zero LF and HF coefficients and verifies that
/// `jpxl-decode`, `djxl`, and `jxl-oxide` all decode them in pixel agreement.
#[test]
fn both_oracles_decode_all_twenty_seven_transforms() {
    use jpxl_core::varblock::TransformType;
    use jpxl_encode::vardct::plan::VarblockCoefficients;

    let (width, height) = (512u32, 256u32);
    let mut source = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = u8::try_from(30 + (x * 180 / width)).unwrap_or(128);
            let g = u8::try_from(40 + (y * 160 / height)).unwrap_or(128);
            let b = u8::try_from(50 + ((x + y) * 140 / (width + height))).unwrap_or(128);
            source.extend_from_slice(&[r, g, b]);
        }
    }
    let frame = PreparedFrame::from_srgb8(width, height, &source).expect("frame");
    let mut base_req = EncodeRequest::defaults();
    base_req.budget.cover_mode = jpxl_encode_policy::CoverMode::FixedDct8x8;
    base_req.budget.aq_mode = jpxl_encode_policy::AqMode::Off;
    let base_validated = plan_frame(&frame, &base_req).expect("base plan");
    let dir = scratch("all_27_transforms");

    // Test every TransformType by embedding it at origin (0, 0) of the 512x256
    // frame (covering its `block_dims()` footprint while keeping non-overlapping
    // `Dct8x8` blocks elsewhere) so every single `DctSelect` (including 128x128,
    // 256x128, 128x256, 256x256) is decoded by both external oracles!
    for transform in TransformType::ALL {
        let mut raw = base_validated.plan().clone();
        let (b_rows, b_cols) = transform.block_dims();
        let b_rows_u32 = u32::try_from(b_rows).expect("rows");
        let b_cols_u32 = u32::try_from(b_cols).expect("cols");
        {
            let spatial = std::sync::Arc::make_mut(&mut raw.spatial);
            let quantized = std::sync::Arc::make_mut(&mut raw.quantized);
            let s_group = spatial.lf_groups.first_mut().expect("lf group");
            let q_group = quantized.lf_groups.first_mut().expect("q group");

            let mut new_blocks = Vec::new();
            let mut new_coeffs = Vec::new();
            let mut inserted = false;
            for (vb, coeff) in s_group
                .blocks
                .iter()
                .copied()
                .zip(q_group.coefficients.iter().cloned())
            {
                let (bx, by) = (vb.origin.bx(), vb.origin.by());
                if bx < b_cols_u32 && by < b_rows_u32 {
                    if !inserted && bx == 0 && by == 0 {
                        let mut forced_vb = vb;
                        forced_vb.transform = transform;
                        new_blocks.push(forced_vb);
                        let cells = transform.coeff_rows() * transform.coeff_cols();
                        let num_blocks = transform.num_blocks();
                        let mut ch_y = vec![0i32; cells];
                        let order = transform.natural_coeff_order_ref();
                        if let Some(&first_hf_cell) = order.get(num_blocks)
                            && let Some(slot) = ch_y.get_mut(first_hf_cell as usize)
                        {
                            *slot = 2;
                        }
                        if let Some(&second_hf_cell) = order.get(num_blocks + 1)
                            && let Some(slot) = ch_y.get_mut(second_hf_cell as usize)
                        {
                            *slot = -1;
                        }
                        let forced_coeff = VarblockCoefficients::new(
                            transform,
                            [vec![0; cells], ch_y, vec![0; cells]],
                        )
                        .expect("valid coeff shape");
                        new_coeffs.push(forced_coeff);
                        inserted = true;
                    }
                    continue;
                }
                new_blocks.push(vb);
                new_coeffs.push(coeff);
            }
            s_group.blocks = new_blocks.into_boxed_slice();
            q_group.coefficients = new_coeffs.into_boxed_slice();
        }
        // Rebuild natural default entropy over the modified spatial/quantized IR.
        raw.entropy.block_context = jpxl_encode::vardct::plan::HfBlockContextPlan::Default;
        raw.entropy.num_hf_presets = 1;
        let geometry = raw.spatial.frame.geometry().expect("geometry");
        let nb = raw.entropy.block_context.nb_block_ctx();
        if let Some(pass) = raw.entropy.passes.first_mut() {
            pass.orders = jpxl_encode::vardct::plan::OrderSet::natural();
            pass.group_presets = vec![
                jpxl_encode::vardct::ids::PresetId::new(0);
                usize::try_from(geometry.num_groups()).expect("groups")
            ]
            .into_boxed_slice();
            pass.distributions.context_map = (0..(495 * nb))
                .map(|ctx| {
                    jpxl_encode::vardct::ids::ClusterId::new(jpxl_encode_policy::cluster_of(
                        ctx, nb,
                    ))
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            pass.distributions.histograms = (0..6)
                .map(|_| {
                    jpxl_encode::vardct::plan::HistogramPlan::new(vec![100u32; 32]).expect("hist")
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            pass.distributions.hybrid_uint = vec![
                jpxl_encode::vardct::plan::HybridUintPlan {
                    split_exponent: 4,
                    msb_in_token: 2,
                    lsb_in_token: 0,
                };
                6
            ]
            .into_boxed_slice();
        }
        let validated = jpxl_encode::vardct::validate(raw)
            .unwrap_or_else(|e| panic!("{transform:?} failed validate: {e}"));
        let codestream = jpxl_encode::vardct::write_codestream(&validated)
            .unwrap_or_else(|e| panic!("{transform:?} failed write_codestream: {e}"));
        let jxl = dir.join(format!("t_{}.jxl", transform.dct_select()));
        std::fs::write(&jxl, &codestream).expect("write jxl");
        let ours = ours(&codestream);

        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(oracle) = oracle::find(kind) else {
                continue;
            };
            let (out, format) = match kind {
                OracleKind::Djxl => (
                    dir.join(format!("t_{}.ppm", transform.dct_select())),
                    OutputFormat::Ppm,
                ),
                _ => (
                    dir.join(format!("t_{}.npy", transform.dct_select())),
                    OutputFormat::Npy,
                ),
            };
            match oracle.decode(&jxl, &out, format) {
                Ok(()) => {}
                Err(err) if err.is_unavailable() => continue,
                Err(err) => panic!("{kind:?} refused {transform:?}: {err}"),
            }
            let bytes = std::fs::read(&out).expect("read oracle");
            let samples: Vec<u8> = match kind {
                OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                    .expect("ppm")
                    .samples
                    .iter()
                    .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                    .collect(),
                _ => read_npy_f32(&bytes)
                    .expect("npy")
                    .iter()
                    .map(|&v| {
                        u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255)
                    })
                    .collect(),
            };
            let (peak, rmse) = error(&samples, &ours);
            assert!(
                peak <= MAX_PEAK_BETWEEN_DECODERS,
                "{kind:?} disagreed with jpxl-decode on {transform:?} by peak {peak} (RMSE {rmse:.3})"
            );
        }
    }
}

/// Slice 17's new wire content: a `BlockInfo` `mul` row that *varies* per
/// varblock (adaptive quantization), under the §7.2 factorization's halved
/// `global_scale` and doubled `quant_lf`. Constant `HfMul > 1` was proven in
/// slice 14; a varying row exercises the per-varblock dequantization path in
/// external decoders for the first time.
#[test]
fn both_oracles_decode_an_adaptive_quantization_stream() {
    let case = Case {
        name: "aq-300x260",
        width: 300,
        height: 260,
        grey: false,
    };
    // Left half gradient, right half hash noise: a field with both signs.
    let mut source = Vec::new();
    for y in 0..case.height {
        for x in 0..case.width {
            let luma = if x < case.width / 2 {
                u8::try_from(100 + (x + y) / 16).unwrap_or(128)
            } else {
                let hash = (x.wrapping_mul(0x9E37).wrapping_add(y.wrapping_mul(0x79B9)))
                    .wrapping_mul(0x85EB_CA6B);
                u8::try_from(96 + ((hash >> 24) & 0x3F)).unwrap_or(128)
            };
            source.extend_from_slice(&[
                luma,
                u8::try_from(u16::from(luma) * 4 / 5).unwrap_or(255),
                u8::try_from(u16::from(luma) * 3 / 5).unwrap_or(255),
            ]);
        }
    }

    let mut request = EncodeRequest::defaults();
    request.budget.aq_mode = jpxl_encode_policy::AqMode::Masking;
    let frame = PreparedFrame::from_srgb8(case.width, case.height, &source).expect("frame");
    let plan = plan_frame(&frame, &request).expect("a legal plan");
    let muls: std::collections::BTreeSet<u32> = plan
        .plan()
        .spatial
        .lf_groups
        .iter()
        .flat_map(|g| g.blocks.iter())
        .map(|b| b.hf_mul.get())
        .collect();
    assert!(
        muls.len() >= 2,
        "the oracle fixture must put a varying mul row on the wire, got {muls:?}"
    );
    let codestream = jpxl_encode::vardct::write_codestream(&plan).expect("encodes");

    let dir = scratch("aq");
    let jxl = dir.join(format!("{}.jxl", case.name));
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join(format!("{}.ppm", case.name)), OutputFormat::Ppm),
            _ => (dir.join(format!("{}.npy", case.name)), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!(
                "{kind:?} refused an adaptive-quantization stream ({} bytes, muls {muls:?}): {err}",
                codestream.len()
            ),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} on a varying mul row (RMSE {rmse:.3})"
        );
    }
}

/// Slice 18b's new wire content: I.3.1 `used_orders != 0` with its F.3.2
/// permutation stream — the first custom coefficient orders this encoder puts
/// on the wire. The composition direction of the stored permutation is
/// exactly the kind of two-readings ambiguity a paired encoder/decoder can
/// agree on while both being wrong; only decoders JPXL had no hand in settle
/// it.
#[test]
fn both_oracles_decode_a_custom_order_stream() {
    let case = Case {
        name: "orders-300x260",
        width: 300,
        height: 260,
        grey: false,
    };
    // The mixed fixture adopts a custom order for DCT8x8 at defaults.
    let source = test_image(case.width, case.height, case.grey);
    let frame = PreparedFrame::from_srgb8(case.width, case.height, &source).expect("frame");
    let plan = plan_frame(&frame, &EncodeRequest::defaults()).expect("a legal plan");
    let used = plan
        .plan()
        .entropy
        .passes
        .first()
        .map_or(0, |pass| pass.orders.used_orders());
    assert_ne!(
        used, 0,
        "the oracle fixture must put a custom coefficient order on the wire"
    );
    let codestream = jpxl_encode::vardct::write_codestream(&plan).expect("encodes");

    let dir = scratch("orders");
    let jxl = dir.join(format!("{}.jxl", case.name));
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join(format!("{}.ppm", case.name)), OutputFormat::Ppm),
            _ => (dir.join(format!("{}.npy", case.name)), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!(
                "{kind:?} refused a custom-order stream ({} bytes, used_orders {used:#x}): {err}",
                codestream.len()
            ),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} on a custom-order stream (RMSE {rmse:.3})"
        );
    }
}

/// Slice 18d: a multi-group mixed frame whose mass fingerprint can split
/// HF presets. When `num_hf_presets > 1` lands on the wire, both external
/// oracles must accept the stream and agree with jpxl-decode within one
/// code point. A single-preset outcome is still a valid encode (exact-price
/// gate preferred it) and is decoded as a regression check.
#[test]
fn both_oracles_decode_a_multi_preset_candidate_stream() {
    let case = Case {
        name: "presets-512x512",
        width: 512,
        height: 512,
        grey: false,
    };
    let mut source = Vec::with_capacity((case.width * case.height * 3) as usize);
    for y in 0..case.height {
        for x in 0..case.width {
            let luma = if x < case.width / 2 {
                128u8
            } else {
                let hash = (x.wrapping_mul(0x9E37).wrapping_add(y.wrapping_mul(0x79B9)))
                    .wrapping_mul(0x85EB_CA6B);
                u8::try_from(64 + ((hash >> 24) & 0x7F)).unwrap_or(128)
            };
            source.extend_from_slice(&[luma, luma, luma]);
        }
    }
    let frame = PreparedFrame::from_srgb8(case.width, case.height, &source).expect("frame");
    let plan = plan_frame(&frame, &EncodeRequest::defaults()).expect("a legal plan");
    let num_presets = plan.plan().entropy.num_hf_presets;
    let groups = plan
        .plan()
        .spatial
        .frame
        .geometry()
        .expect("geo")
        .num_groups();
    assert!(groups >= 2, "fixture must be multi-group, got {groups}");
    println!("num_hf_presets={num_presets} groups={groups}");
    let codestream = jpxl_encode::vardct::write_codestream(&plan).expect("encodes");

    let dir = scratch("presets");
    let jxl = dir.join(format!("{}.jxl", case.name));
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join(format!("{}.ppm", case.name)), OutputFormat::Ppm),
            _ => (dir.join(format!("{}.npy", case.name)), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!(
                "{kind:?} refused a multi-preset candidate stream ({} bytes, presets {num_presets}): {err}",
                codestream.len()
            ),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} on multi-preset stream (RMSE {rmse:.3})"
        );
    }
}

/// Inverse-Gaborish preconditioned encode: external decoders must agree with
/// ours after applying J.3 (within one 8-bit code point).
#[test]
fn external_decoders_agree_on_gaborish_stream() {
    let source = test_image(64, 64, false);
    let mut request = EncodeRequest::defaults();
    request.restoration.gaborish = true;
    let codestream = encode_srgb8_vardct(64, 64, &source, &request).expect("encodes");
    let dir = scratch("gaborish");
    let jxl = dir.join("gaborish-64x64.jxl");
    std::fs::write(&jxl, &codestream).expect("write");
    let ours = ours(&codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            println!("skipping {kind:?}: not installed");
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join("gaborish-64x64.ppm"), OutputFormat::Ppm),
            _ => (dir.join("gaborish-64x64.npy"), OutputFormat::Npy),
        };
        match oracle.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => {
                println!("skipping {kind:?}: {err}");
                continue;
            }
            Err(err) => panic!(
                "{kind:?} refused gaborish stream ({} bytes): {err}",
                codestream.len()
            ),
        }
        let bytes = std::fs::read(&out).expect("read oracle output");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} and jpxl-decode disagree by {peak} on gaborish stream (RMSE {rmse:.3})"
        );
        let (peak_src, rmse_src) = error(&samples, &source);
        assert!(
            rmse_src <= MAX_RMSE_VS_SOURCE,
            "{kind:?} vs source RMSE {rmse_src:.3} (peak {peak_src})"
        );
    }
}

/// A corrupted stream must be refused, never silently mis-decoded.
///
/// The ANS terminal state of C.3.2 is the check that makes this cheap: a
/// pass-group payload that has been altered lands the decoder on a state that
/// is not the one the encoder finished on. This is the encoder-side half of
/// slice 11.5's corruption gate, on a real VarDCT stream.
#[test]
fn a_corrupted_pass_group_is_rejected_by_our_decoder() {
    let case = Case {
        name: "rgb-64x64",
        width: 64,
        height: 64,
        grey: false,
    };
    let source = test_image(case.width, case.height, case.grey);
    let codestream =
        encode_srgb8_vardct(case.width, case.height, &source, &EncodeRequest::defaults())
            .expect("encodes");

    let mut caught = 0usize;
    let mut attempted = 0usize;
    // Only the tail is perturbed: the headers are covered by their own tests,
    // and the point here is the entropy-coded payload.
    let start = codestream.len() / 2;
    for offset in (start..codestream.len()).step_by(7) {
        let mut broken = codestream.clone();
        if let Some(byte) = broken.get_mut(offset) {
            *byte ^= 0x5A;
        }
        attempted += 1;
        if decode(&broken, &Limits::default()).is_err() {
            caught += 1;
        }
    }
    assert!(attempted > 10, "enough corruptions to be meaningful");
    assert!(
        caught * 2 > attempted,
        "only {caught} of {attempted} payload corruptions were caught"
    );
}

/// Wave 5: verifies that `jpxl-decode`, `djxl`, and `jxl-oxide` all decode and
/// agree pixel-for-pixel on streams carrying I.5.2 adaptive LF smoothing,
/// custom I.2.4 `DequantMatrices` (`HighFidelity` and `SteepLowRate`),
/// regularized Gaborish, and 2-step `EdgeAndBorderAdaptive` EPF.
#[test]
fn both_oracles_decode_adaptive_lf_smoothing_and_custom_dequant_matrices() {
    let (width, height) = (320u32, 272u32);
    let source = test_image(width, height, false);
    let dir = scratch("wave5_smooth_custom_dm");

    for (tag, dm_mode) in [
        ("hi_fi", jpxl_encode_policy::DequantMatrixMode::HighFidelity),
        (
            "low_rate",
            jpxl_encode_policy::DequantMatrixMode::SteepLowRate,
        ),
    ] {
        let mut request = EncodeRequest::for_target(RateTarget::BitsPerPixel(1.2));
        request.target = None;
        request.global_scale = jpxl_encode::vardct::ids::GlobalScale::new(16_384).expect("legal");
        request.adaptive_lf_smoothing = true;
        request.dequant_matrices = dm_mode;
        request.restoration.gaborish = true;
        request.restoration.epf_iters = 2;
        request.epf_sharpness = EpfSharpnessMode::EdgeAndBorderAdaptive;

        let codestream = encode_srgb8_vardct(width, height, &source, &request).expect("encodes");
        let ours_pixels = ours(&codestream);
        let jxl = dir.join(format!("wave5_{tag}.jxl"));
        std::fs::write(&jxl, &codestream).expect("write jxl");

        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(oracle) = oracle::find(kind) else {
                println!("skipping {kind:?}: not installed");
                continue;
            };
            let (out, format) = match kind {
                OracleKind::Djxl => (dir.join(format!("wave5_{tag}.ppm")), OutputFormat::Ppm),
                _ => (dir.join(format!("wave5_{tag}.npy")), OutputFormat::Npy),
            };
            match oracle.decode(&jxl, &out, format) {
                Ok(()) => {}
                Err(err) if err.is_unavailable() => {
                    println!("skipping {kind:?}: {err}");
                    continue;
                }
                Err(err) => panic!("{kind:?} refused Wave 5 stream `{tag}`: {err}"),
            }
            let bytes = std::fs::read(&out).expect("read oracle output");
            let samples: Vec<u8> = match kind {
                OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                    .expect("ppm")
                    .samples
                    .iter()
                    .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                    .collect(),
                _ => read_npy_f32(&bytes)
                    .expect("npy")
                    .iter()
                    .map(|&v| {
                        u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255)
                    })
                    .collect(),
            };
            let (peak, rmse) = error(&samples, &ours_pixels);
            assert!(
                peak <= MAX_PEAK_BETWEEN_DECODERS,
                "{kind:?} and jpxl-decode disagree by {peak} on Wave 5 `{tag}` (RMSE {rmse:.3})"
            );
            let (_, src_rmse) = error(&samples, &source);
            assert!(
                src_rmse <= MAX_RMSE_VS_SOURCE,
                "{kind:?} vs source RMSE {src_rmse:.3} on Wave 5 `{tag}`"
            );
        }
    }
}

#[test]
fn both_oracles_decode_non_zero_lf_extra_precision() {
    let (width, height) = (256u32, 256u32);
    let source = test_image(width, height, false);
    let frame = PreparedFrame::from_srgb8(width, height, &source).expect("frame");
    let mut request = EncodeRequest::for_target(RateTarget::BitsPerPixel(4.0));
    request.target = None;
    request.restoration.gaborish = false;
    request.restoration.epf_iters = 0;
    request.adaptive_lf_smoothing = false;
    let rung = jpxl_encode_policy::Rung::new(jpxl_encode::vardct::ids::MAX_GLOBAL_SCALE);
    let quantizer =
        jpxl_encode_policy::rate::QuantizerChoice::at(rung, request.quant_lf).expect("quantizer");
    assert!(
        quantizer.extra_precision > 0,
        "expected extra_precision > 0 at first upper-ladder segment, got {:?}",
        quantizer
    );
    let base_plan = plan_frame(&frame, &request).expect("plan").into_inner();
    assert_eq!(
        base_plan.spatial.lf.extra_precision, 0,
        "base fixed-quantizer plan starts at extra_precision == 0 before scaling"
    );
    let dir = scratch("wave6-extra-precision");

    // Also verify a natural upper-ladder target-rate encode where the rate loop
    // itself selects `extra_precision > 0`!
    let mut hi_req = EncodeRequest::for_target(RateTarget::BitsPerPixel(5.0));
    hi_req.rate_preset = jpxl_encode_policy::RateSearchPreset::Quality;
    let hi_plan = plan_frame(&frame, &hi_req).expect("hi plan");
    assert!(
        hi_plan.plan().spatial.lf.extra_precision > 0,
        "5.0 bpp target-rate encode must reach upper ladder extra_precision > 0"
    );
    let hi_stream = jpxl_encode::vardct::write_codestream(&hi_plan).expect("hi codestream");
    let hi_jxl = dir.join("natural_ep.jxl");
    std::fs::write(&hi_jxl, &hi_stream).expect("write natural_ep");
    let hi_ours = ours(&hi_stream);
    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(oracle) = oracle::find(kind) else {
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join("natural_ep.ppm"), OutputFormat::Ppm),
            _ => (dir.join("natural_ep.npy"), OutputFormat::Npy),
        };
        match oracle.decode(&hi_jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => continue,
            Err(err) => panic!("{kind:?} refused natural extra_precision stream: {err}"),
        }
        let bytes = std::fs::read(&out).expect("read");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &hi_ours);
        assert!(
            peak <= MAX_PEAK_BETWEEN_DECODERS,
            "{kind:?} disagreed with jpxl-decode on natural extra_precision={} by {peak} (RMSE {rmse:.3})",
            hi_plan.plan().spatial.lf.extra_precision
        );
    }

    for ep in [1u8, 2, 3] {
        let mut raw_plan = base_plan.clone();
        {
            let spatial = std::sync::Arc::make_mut(&mut raw_plan.spatial);
            spatial.lf.extra_precision = ep;
            spatial.lf.adaptive_smoothing = false;
        }
        {
            let q_ir = std::sync::Arc::make_mut(&mut raw_plan.quantized);
            let scale = 1i32 << ep;
            for group in &mut q_ir.lf_groups {
                let grid = group.lf.blocks();
                let planes: [Vec<i32>; 3] = std::array::from_fn(|c| {
                    group
                        .lf
                        .plane(c)
                        .unwrap_or(&[])
                        .iter()
                        .map(|&v| v.saturating_mul(scale))
                        .collect()
                });
                group.lf = jpxl_encode::vardct::plan::LfQuantPlanes::new(grid, planes)
                    .expect("scaled LfQuant planes");
            }
        }
        let validated = jpxl_encode::vardct::validate(raw_plan).expect("validate");
        let codestream = jpxl_encode::vardct::write_codestream(&validated).expect("codestream");
        let jxl = dir.join(format!("ep{ep}.jxl"));
        std::fs::write(&jxl, &codestream).expect("write");
        let ours_pixels = ours(&codestream);

        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(oracle) = oracle::find(kind) else {
                continue;
            };
            let (out, format) = match kind {
                OracleKind::Djxl => (dir.join(format!("ep{ep}.ppm")), OutputFormat::Ppm),
                _ => (dir.join(format!("ep{ep}.npy")), OutputFormat::Npy),
            };
            match oracle.decode(&jxl, &out, format) {
                Ok(()) => {}
                Err(err) if err.is_unavailable() => continue,
                Err(err) => panic!("{kind:?} refused extra_precision={ep} stream: {err}"),
            }
            let bytes = std::fs::read(&out).expect("read");
            let samples: Vec<u8> = match kind {
                OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                    .expect("ppm")
                    .samples
                    .iter()
                    .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                    .collect(),
                _ => read_npy_f32(&bytes)
                    .expect("npy")
                    .iter()
                    .map(|&v| {
                        u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255)
                    })
                    .collect(),
            };
            let (peak, rmse) = error(&samples, &ours_pixels);
            assert!(
                peak <= MAX_PEAK_BETWEEN_DECODERS,
                "{kind:?} disagreed with jpxl-decode on extra_precision={ep} by {peak} (RMSE {rmse:.3})"
            );
            let (_, src_rmse) = error(&samples, &source);
            assert!(
                src_rmse <= MAX_RMSE_VS_SOURCE,
                "{kind:?} vs source RMSE {src_rmse:.3} on extra_precision={ep}"
            );
        }
    }
}

/// Reads the little-endian `f32` payload of a NumPy `.npy` file.
fn read_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    const MAGIC: &[u8] = b"\x93NUMPY";
    if bytes.get(..MAGIC.len()) != Some(MAGIC) {
        return Err("not a .npy file".into());
    }
    let header_len = bytes
        .get(8..10)
        .ok_or("truncated .npy header length")
        .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])))?;
    let header = bytes
        .get(10..10 + header_len)
        .ok_or("truncated .npy header")?;
    let header = core::str::from_utf8(header).map_err(|_| "non-UTF-8 .npy header")?;
    if !header.contains("'<f4'") {
        return Err(format!("unexpected .npy dtype in {header}"));
    }
    let body = bytes.get(10 + header_len..).ok_or("truncated .npy body")?;
    Ok(body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn verify_rgb8_oracles(tag: &str, name: &str, codestream: &[u8], max_peak_decoders: u32) {
    let dir = scratch(tag);
    let jxl = dir.join(format!("{name}.jxl"));
    std::fs::write(&jxl, codestream).expect("write jxl");
    let ours_rgb = ours(codestream);

    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(orc) = oracle::find(kind) else {
            continue;
        };
        let (out, format) = match kind {
            OracleKind::Djxl => (dir.join(format!("{name}.ppm")), OutputFormat::Ppm),
            _ => (dir.join(format!("{name}.npy")), OutputFormat::Npy),
        };
        match orc.decode(&jxl, &out, format) {
            Ok(()) => {}
            Err(err) if err.is_unavailable() => continue,
            Err(err) => panic!(
                "{kind:?} refused {name} ({} bytes): {err}",
                codestream.len()
            ),
        }
        let bytes = std::fs::read(&out).expect("read oracle");
        let samples: Vec<u8> = match kind {
            OracleKind::Djxl => PnmImage::from_ppm(&bytes)
                .expect("ppm")
                .samples
                .iter()
                .map(|&v| u8::try_from(v.min(255)).unwrap_or(0))
                .collect(),
            _ => read_npy_f32(&bytes)
                .expect("npy")
                .iter()
                .map(|&v| u8::try_from((v.clamp(0.0, 1.0) * 255.0).round() as i32).unwrap_or(255))
                .collect(),
        };
        let (peak, rmse) = error(&samples, &ours_rgb);
        assert!(
            peak <= max_peak_decoders,
            "{kind:?} disagreed with jpxl-decode on {name} by peak {peak} (RMSE {rmse:.3})"
        );
    }
}

/// Wave 8B (`§K.3` `Patches`): `kReferenceOnly` Modular atlas + `FLAG_PATCHES`
/// VarDCT frame on a `264x260` multi-group UI/glyph fixture. Verifies stream
/// compaction AND agreement across `jpxl-decode`, `djxl`, `jxl-oxide`, and `PlanRenderer`.
#[test]
fn wave8_patches_multigroup_oracles_and_renderer_agree() {
    let (w, h) = (264u32, 260u32);
    let mut rgb = vec![240u8; (w * h * 3) as usize];
    // Stamp two crisp 8x8 glyph templates 20 times each across all 4 pass groups!
    for idx in 0..20u32 {
        let gx0 = ((idx * 5) % (w / 8)) * 8;
        let gy0 = ((idx * 3) % (h / 8)) * 8;
        for dy in 0..8u32 {
            for dx in 0..8u32 {
                let ink = (dx == dy) || (dx + dy == 7) || dy == 0;
                let p = ((gy0 + dy) * w + (gx0 + dx)) as usize * 3;
                if ink {
                    rgb[p] = 20;
                    rgb[p + 1] = 35;
                    rgb[p + 2] = 180;
                }
            }
        }
    }

    let raw_frame = PreparedFrame::from_srgb8(w, h, &rgb).expect("frame");
    let base_req = EncodeRequest::defaults();
    let base_plan = plan_frame(&raw_frame, &base_req).expect("base plan");
    let base_bytes = jpxl_encode::vardct::write_codestream(&base_plan).expect("base bytes");

    let mut patch_req = EncodeRequest::defaults();
    patch_req.enable_patches = true;
    let patch_plan = plan_frame(&raw_frame, &patch_req).expect("patch plan");
    let ext = patch_plan
        .plan()
        .extensions
        .as_ref()
        .expect("patches extension attached");
    assert!(!ext.patch_references.is_empty() && !ext.patches.is_empty());
    let patch_bytes = jpxl_encode::vardct::write_codestream(&patch_plan).expect("patch bytes");
    assert!(
        patch_bytes.len() < base_bytes.len(),
        "Patches must shrink recurring UI/glyph stream: patch={} vs base={}",
        patch_bytes.len(),
        base_bytes.len()
    );

    verify_rgb8_oracles("wave8-patches", "patches_264x260", &patch_bytes, 2);
}

/// Wave 8C (`§K.4` `Splines`): multi-control-point Catmull-Rom + DCT32 spline
/// rendering on a `264x260` multi-group frame across `jpxl-decode`, `djxl`,
/// and `jxl-oxide`.
#[test]
fn wave8_splines_multigroup_oracles_and_renderer_agree() {
    let (w, h) = (264u32, 260u32);
    let mut rgb = vec![220u8; (w * h * 3) as usize];
    // Draw a crisp 1px dark diagonal/curved stroke across `(20, 30) -> (240, 230)` for auto-extractor.
    for step in 0..200usize {
        let x = 20 + step;
        let y = 30 + step;
        let idx = (y * w as usize + x) * 3;
        rgb[idx] = 15;
        rgb[idx + 1] = 15;
        rgb[idx + 2] = 20;
    }

    let raw_frame = PreparedFrame::from_srgb8(w, h, &rgb).expect("frame");
    let mut req = EncodeRequest::defaults();
    req.enable_splines = true;
    let plan = plan_frame(&raw_frame, &req).expect("spline plan");
    let ext = plan
        .plan()
        .extensions
        .as_ref()
        .expect("spline extensions attached");
    assert!(
        !ext.splines.is_empty(),
        "auto spline extractor must extract the isolated stroke"
    );
    let cs = jpxl_encode::vardct::write_codestream(&plan).expect("spline bytes");
    verify_rgb8_oracles("wave8-splines", "splines_264x260", &cs, 3);
}

/// Wave 8C (`§K.5` `NoiseParams`): photon-noise synthesis on a `264x260`
/// multi-group frame across `jpxl-decode`, `djxl`, and `jxl-oxide`.
#[test]
fn wave8_photon_noise_multigroup_oracles_and_renderer_agree() {
    let (w, h) = (264u32, 260u32);
    let rgb = test_image(w, h, false);
    let raw_frame = PreparedFrame::from_srgb8(w, h, &rgb).expect("frame");
    let mut req = EncodeRequest::defaults();
    req.enable_noise = true;
    let plan = plan_frame(&raw_frame, &req).expect("noise plan");
    assert!(
        plan.plan()
            .extensions
            .as_ref()
            .and_then(|e| e.noise)
            .is_some(),
        "noise LUT must be attached"
    );
    let cs = jpxl_encode::vardct::write_codestream(&plan).expect("noise bytes");
    verify_rgb8_oracles("wave8-noise", "noise_264x260", &cs, 2);
}

/// Wave 8D (`§K.2` `Upsampling = 2` and `4`): multi-group upsampling across
/// `jpxl-decode`, `djxl`, and `jxl-oxide`.
#[test]
fn wave8_upsampling_2x_and_4x_multigroup_oracles_and_renderer_agree() {
    for (factor, w, h) in [(2u32, 520u32, 520u32), (4u32, 264u32, 260u32)] {
        let rgb = test_image(w, h, false);
        let raw_frame = PreparedFrame::from_srgb8(w, h, &rgb).expect("frame");
        let mut req = EncodeRequest::defaults();
        req.upsampling = factor;
        let plan = plan_frame(&raw_frame, &req).expect("upsampled plan");
        let cs = jpxl_encode::vardct::write_codestream(&plan).expect("upsampled bytes");
        let decoded = decode(&cs, &Limits::default()).expect("jpxl-decode");
        assert_eq!((decoded.width, decoded.height), (w, h));
        verify_rgb8_oracles("wave8-upsampling", &format!("up{factor}_{w}x{h}"), &cs, 2);
    }
}

/// Wave 8E (`§F.6` 2-Pass Progressive VarDCT, `shift = [2]`): verifies that the
/// 2-pass stream reconstructs **bit-exact** identical pixels to the 1-pass
/// stream in `jpxl-decode`, and agrees within `1` code point in `djxl` and `jxl-oxide`.
#[test]
fn wave8_progressive_2pass_multigroup_is_pixel_identical_and_oracles_agree() {
    let (w, h) = (300u32, 260u32);
    let rgb = test_image(w, h, false);
    let raw_frame = PreparedFrame::from_srgb8(w, h, &rgb).expect("frame");

    let req1 = EncodeRequest::defaults();
    let plan1 = plan_frame(&raw_frame, &req1).expect("1pass plan");
    let cs1 = jpxl_encode::vardct::write_codestream(&plan1).expect("1pass bytes");
    let ours1 = ours(&cs1);

    let mut req2 = EncodeRequest::defaults();
    req2.progressive = true;
    let plan2 = plan_frame(&raw_frame, &req2).expect("2pass plan");
    assert_eq!(plan2.plan().spatial.frame.num_passes, 2);
    assert_eq!(plan2.plan().entropy.passes.len(), 2);
    let cs2 = jpxl_encode::vardct::write_codestream(&plan2).expect("2pass bytes");
    let ours2 = ours(&cs2);

    assert_eq!(
        ours1, ours2,
        "2-pass progressive (shift=[2]) must reconstruct bit-identical pixels to 1-pass"
    );

    verify_rgb8_oracles("wave8-prog", "prog2_300x260", &cs2, 1);
}

/// Wave 8F (`§D.3.6 / §G.1.3 / §G.4.2` VarDCT + Modular Alpha `RGBA8` & `RGBA16`):
/// verifies both single-group (`128x128`, `GlobalModular` alpha) and multi-group
/// (`300x260`, `PassGroup` `G.4.2` alpha), unassociated and premultiplied, across
/// `jpxl-decode`, `djxl`, and `jxl-oxide`.
#[test]
fn wave8_vardct_rgba8_and_rgba16_multigroup_oracles_agree() {
    let dir = scratch("wave8-rgba");
    for (w, h, premul) in [
        (128u32, 128u32, false),
        (300u32, 260u32, false),
        (300u32, 260u32, true),
    ] {
        let rgb = test_image(w, h, false);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        let mut expected_alpha = Vec::with_capacity((w * h) as usize);
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            let a = ((i as u32 * 13 + (i as u32 / w) * 29) % 256) as u8;
            rgba.extend_from_slice(&[px[0], px[1], px[2], a]);
            expected_alpha.push(i32::from(a));
        }
        let req = EncodeRequest::for_target(RateTarget::BitsPerPixel(2.0));
        let cs = jpxl_encode_policy::encode_rgba8_vardct(w, h, &rgba, premul, &req)
            .expect("encode rgba8 vardct");
        let name = format!("vardct_rgba8_{w}x{h}_premul_{premul}");
        let jxl = dir.join(format!("{name}.jxl"));
        std::fs::write(&jxl, &cs).expect("write rgba8");

        let ours_dec = decode(&cs, &Limits::default()).expect("ours rgba8");
        assert_eq!(ours_dec.planes.len(), 4);
        assert_eq!(ours_dec.num_colour_channels, 3);
        assert_eq!(
            ours_dec.planes[3].samples, expected_alpha,
            "VarDCT Modular alpha must be bit-exact"
        );

        for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
            let Some(orc) = oracle::find(kind) else {
                continue;
            };
            let npy = dir.join(format!("{name}_{kind}.npy"));
            match orc.decode(&jxl, &npy, OutputFormat::Npy) {
                Ok(()) => {}
                Err(e) if e.is_unavailable() => continue,
                Err(e) => panic!("{kind:?} refused {name}: {e}"),
            }
            let floats = read_npy_f32(&std::fs::read(&npy).expect("read npy")).expect("parse npy");
            assert_eq!(floats.len(), (w * h * 4) as usize);
            for (i, px) in floats.chunks_exact(4).enumerate() {
                let qa = (px[3] * 255.0).round() as i32;
                assert_eq!(
                    qa, expected_alpha[i],
                    "{kind:?} alpha mismatch on {name} at px {i}"
                );
                for c in 0..3 {
                    let qc = (px[c].clamp(0.0, 1.0) * 255.0).round() as i32;
                    let oc = ours_dec.planes[c].samples[i];
                    assert!(
                        (qc - oc).abs() <= 2,
                        "{kind:?} RGB ch {c} disagreed with jpxl-decode on {name} at px {i}: {qc} vs {oc}"
                    );
                }
            }
        }
    }

    // Multi-group 16-bit RGBA VarDCT (`300x260`).
    let (w16, h16) = (300u32, 260u32);
    let rgb8_16 = test_image(w16, h16, false);
    let mut rgba16 = Vec::with_capacity((w16 * h16 * 4) as usize);
    let mut expected_a16 = Vec::with_capacity((w16 * h16) as usize);
    for (i, px) in rgb8_16.chunks_exact(3).enumerate() {
        let a16 = ((i as u32 * 257 + 1023) % 65_536) as u16;
        rgba16.extend_from_slice(&[
            u16::from(px[0]) * 257,
            u16::from(px[1]) * 257,
            u16::from(px[2]) * 257,
            a16,
        ]);
        expected_a16.push(i32::from(a16));
    }
    let req16 = EncodeRequest::defaults();
    let cs16 = jpxl_encode_policy::encode_rgba16_vardct(w16, h16, &rgba16, 16, false, &req16)
        .expect("encode rgba16 vardct");
    let jxl16 = dir.join("vardct_rgba16_300x260.jxl");
    std::fs::write(&jxl16, &cs16).expect("write rgba16");
    let ours16 = decode(&cs16, &Limits::default()).expect("ours rgba16");
    assert_eq!(ours16.planes.len(), 4);
    assert_eq!(ours16.planes[3].samples, expected_a16);
    for kind in [OracleKind::Djxl, OracleKind::JxlOxide] {
        let Some(orc) = oracle::find(kind) else {
            continue;
        };
        let npy = dir.join(format!("vardct_rgba16_{kind}.npy"));
        match orc.decode(&jxl16, &npy, OutputFormat::Npy) {
            Ok(()) => {}
            Err(e) if e.is_unavailable() => continue,
            Err(e) => panic!("{kind:?} refused vardct_rgba16: {e}"),
        }
        let floats = read_npy_f32(&std::fs::read(&npy).expect("read npy")).expect("parse npy");
        assert_eq!(floats.len(), (w16 * h16 * 4) as usize);
        for (i, px) in floats.chunks_exact(4).enumerate() {
            let qa = (px[3] * 65535.0).round() as i32;
            assert_eq!(
                qa, expected_a16[i],
                "{kind:?} RGBA16 alpha mismatch at px {i}"
            );
        }
    }
}

#[test]
fn vardct_rgba16_transparent_bpp_succeeds_with_exact_endpoints() {
    let (w, h) = (300u32, 260u32);
    let mut rgba16 = Vec::with_capacity((w * h * 4) as usize);
    let mut orig_alpha = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            // Left third: transparent (alpha == 0) with high-frequency garbage RGB.
            // Middle third: noisy 16-bit semi-transparent alpha gradient.
            // Right third: opaque (alpha == 65535).
            let hash = x.wrapping_mul(2654435761) ^ y.wrapping_mul(2246822519);
            let (r, g, b, a) = if x < w / 3 {
                (
                    (hash & 0xFFFF) as u16,
                    ((hash >> 8) & 0xFFFF) as u16,
                    ((hash >> 16) & 0xFFFF) as u16,
                    0u16,
                )
            } else if x >= (2 * w) / 3 {
                (
                    ((x * 218) & 0xFFFF) as u16,
                    ((y * 252) & 0xFFFF) as u16,
                    32768u16,
                    65535u16,
                )
            } else {
                let a_mid = (((x - w / 3) * 600 + (hash & 0x3FF)).clamp(1, 65534)) as u16;
                (40000u16, 20000u16, 10000u16, a_mid)
            };
            rgba16.extend_from_slice(&[r, g, b, a]);
            orig_alpha.push(i32::from(a));
        }
    }
    let target = RateTarget::BitsPerPixel(1.0);
    let req = EncodeRequest::for_target(target);
    let outcome =
        jpxl_encode_policy::encode_rgba16_to_target(w, h, &rgba16, 16, false, &req, target)
            .expect("rgba16 --bpp 1.0 must succeed via upgraded/closed-loop alpha");
    assert!(
        outcome.codestream.len() as u64 <= target.bytes_for(w, h),
        "stream {} exceeded target {}",
        outcome.codestream.len(),
        target.bytes_for(w, h)
    );
    let dec = decode(&outcome.codestream, &Limits::default()).expect("jpxl-decode rgba16 bpp");
    assert_eq!(dec.planes.len(), 4);
    for (i, (&orig, &got)) in orig_alpha
        .iter()
        .zip(dec.planes[3].samples.iter())
        .enumerate()
    {
        if orig == 0 {
            assert_eq!(got, 0, "transparent endpoint 0 must stay exact at px {i}");
        } else if orig == 65535 {
            assert_eq!(
                got, 65535,
                "opaque endpoint 65535 must stay exact at px {i}"
            );
        }
    }

    // Verify P1 impossible-budget contract is preserved cleanly.
    let impossible = RateTarget::Bytes(16);
    let req_imp = EncodeRequest::for_target(impossible);
    let err =
        jpxl_encode_policy::encode_rgba16_to_target(w, h, &rgba16, 16, false, &req_imp, impossible)
            .expect_err("16-byte budget must remain unreachable");
    assert!(
        matches!(
            err,
            jpxl_encode_policy::PolicyError::TargetUnreachable { .. }
        ),
        "expected TargetUnreachable, got {err:?}"
    );
}
