//! Byte-exact `serialize(parse(x)) == x` round-trip over real JPEG fixtures.
//!
//! Every fixture is produced by libjpeg-turbo (`cjpeg`) or Pillow from
//! synthetic original content; see `tests/fixtures/generate.py` and the
//! per-file `*.jpg.prov` provenance sidecars. The images are 385×259 — many
//! MCUs, non-multiple-of-16 edges, and (for subsampled cases) differing
//! interleaved / non-interleaved block counts — so the round-trip exercises
//! edge padding blocks, restart cadence, and padding bits, not just a happy
//! single-block path.

#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests index their own just-loaded data; a panic here is a failing \
              test, which is the intended signal"
)]

use std::path::PathBuf;

use jpxl_jpeg::{parse, serialize};

fn fixture(name: &str) -> Vec<u8> {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("reading fixture {name}: {e}"))
}

/// Parses then re-serializes, asserting byte-for-byte identity, and returns the
/// parsed model so callers can additionally assert structural facts.
fn assert_roundtrip(name: &str) -> jpxl_jpeg::Jpeg {
    let original = fixture(name);
    let jpeg = parse(&original).unwrap_or_else(|e| panic!("parse {name}: {e}"));
    let reemitted = serialize(&jpeg).unwrap_or_else(|e| panic!("serialize {name}: {e}"));
    assert_eq!(
        original.len(),
        reemitted.len(),
        "{name}: length differs ({} vs {})",
        original.len(),
        reemitted.len()
    );
    if original != reemitted {
        // Report the first divergence to make failures debuggable.
        let at = original
            .iter()
            .zip(&reemitted)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "{name}: byte mismatch at offset {at}: original 0x{:02X} != re-emitted 0x{:02X}",
            original[at], reemitted[at]
        );
    }
    jpeg
}

// ---- Baseline sequential ---------------------------------------------------

#[test]
fn roundtrip_baseline_444_is_bit_exact() {
    let j = assert_roundtrip("base_444.jpg");
    let f = j.frame.as_ref().expect("frame");
    assert_eq!((f.width, f.height), (385, 259));
    assert_eq!(f.components.len(), 3, "YCbCr");
    // Prove parsing produced real coefficients, not an empty pass-through.
    let any_ac = j
        .planes
        .iter()
        .any(|p| p.blocks.iter().any(|b| b.iter().skip(1).any(|&c| c != 0)));
    assert!(any_ac, "expected some nonzero AC coefficients");
}

#[test]
fn roundtrip_baseline_422_is_bit_exact() {
    let j = assert_roundtrip("base_422.jpg");
    let f = j.frame.as_ref().unwrap();
    assert_eq!((f.components[0].h, f.components[0].v), (2, 1));
}

#[test]
fn roundtrip_baseline_420_is_bit_exact() {
    let j = assert_roundtrip("base_420.jpg");
    let f = j.frame.as_ref().unwrap();
    assert_eq!((f.components[0].h, f.components[0].v), (2, 2));
}

#[test]
fn roundtrip_baseline_440_is_bit_exact() {
    assert_roundtrip("base_440.jpg");
}

#[test]
fn roundtrip_baseline_grayscale_is_bit_exact() {
    let j = assert_roundtrip("base_gray.jpg");
    assert_eq!(j.frame.as_ref().unwrap().components.len(), 1);
}

#[test]
fn roundtrip_baseline_high_quality_dense_coeffs_is_bit_exact() {
    assert_roundtrip("base_q98.jpg");
}

#[test]
fn roundtrip_baseline_low_quality_sparse_coeffs_is_bit_exact() {
    assert_roundtrip("base_q20.jpg");
}

// ---- Restart intervals -----------------------------------------------------

#[test]
fn roundtrip_baseline_restart_interval_is_bit_exact() {
    let j = assert_roundtrip("base_restart.jpg");
    // The restart interval must have been captured as a DRI segment.
    let has_dri = j
        .segments
        .iter()
        .any(|s| matches!(s, jpxl_jpeg::Segment::Dri(_)));
    assert!(has_dri, "expected a DRI segment");
}

#[test]
fn roundtrip_baseline_restart_rows_is_bit_exact() {
    assert_roundtrip("base_restart_rows.jpg");
}

// ---- Progressive -----------------------------------------------------------

#[test]
fn roundtrip_progressive_444_is_bit_exact() {
    let j = assert_roundtrip("prog_444.jpg");
    // A progressive frame has multiple SOS segments (spectral selection).
    let scans = j
        .segments
        .iter()
        .filter(|s| matches!(s, jpxl_jpeg::Segment::Sos(_)))
        .count();
    assert!(
        scans > 1,
        "progressive stream should have several scans, got {scans}"
    );
}

#[test]
fn roundtrip_progressive_420_is_bit_exact() {
    assert_roundtrip("prog_420.jpg");
}

#[test]
fn roundtrip_progressive_grayscale_is_bit_exact() {
    assert_roundtrip("prog_gray.jpg");
}

#[test]
fn roundtrip_progressive_restart_is_bit_exact() {
    assert_roundtrip("prog_restart.jpg");
}

#[test]
fn roundtrip_progressive_low_quality_is_bit_exact() {
    assert_roundtrip("prog_q30.jpg");
}

// ---- Metadata and trailing data -------------------------------------------

#[test]
fn roundtrip_exif_icc_metadata_is_bit_exact() {
    let j = assert_roundtrip("meta_exif_icc.jpg");
    let has_app = j
        .segments
        .iter()
        .any(|s| matches!(s, jpxl_jpeg::Segment::App(_)));
    assert!(has_app, "expected APPn metadata segments");
}

#[test]
fn roundtrip_xmp_metadata_is_bit_exact() {
    let j = assert_roundtrip("meta_xmp.jpg");
    let has_app = j
        .segments
        .iter()
        .any(|s| matches!(s, jpxl_jpeg::Segment::App(_)));
    assert!(has_app, "expected an APP1 XMP segment");
}

#[test]
fn roundtrip_trailing_garbage_after_eoi_is_bit_exact() {
    let j = assert_roundtrip("trailing_garbage.jpg");
    assert!(!j.tail.is_empty(), "trailing bytes should be captured");
}

// ---- 4-component CMYK / YCCK with Adobe APP14 ------------------------------

/// Constructs a valid 4-component baseline sequential JPEG with an Adobe
/// `APP14` marker (`transform = 0` for CMYK, `transform = 2` for YCCK),
/// 4 quantization tables, 2 DC + 2 AC Huffman tables, and nonzero DC/AC
/// coefficients across multiple MCUs.
fn build_four_component_jpeg(
    width: u16,
    height: u16,
    sampling: [(u8, u8); 4],
    comp_ids: [u8; 4],
    adobe_transform: u8,
) -> (Vec<u8>, Vec<Vec<[i16; 64]>>) {
    use jpxl_jpeg::bitio::{EntropyWriter, Padding};
    use jpxl_jpeg::coeff::{magnitude_category, mantissa_bits};
    use jpxl_jpeg::huffman::HuffmanTable;
    use jpxl_jpeg::units::ZIGZAG_TO_NATURAL;

    // Two distinct valid DC tables (ids 0 and 1) and two distinct AC tables (ids 0 and 1).
    let dc0 = HuffmanTable::new(
        0,
        0,
        [0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        (0..12u8).collect(),
    )
    .expect("dc0");
    let dc1 = HuffmanTable::new(
        0,
        1,
        [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        (0..12u8).collect(),
    )
    .expect("dc1");
    let mut ac_vals = vec![0x00u8, 0xF0];
    for run in 0..16u8 {
        for size in 1..=10u8 {
            ac_vals.push((run << 4) | size);
        }
    }
    let ac0 = HuffmanTable::new(
        1,
        0,
        [0, 0, 0, 0, 0, 0, 0, 162, 0, 0, 0, 0, 0, 0, 0, 0],
        ac_vals.clone(),
    )
    .expect("ac0");
    let ac1 = HuffmanTable::new(
        1,
        1,
        [0, 0, 0, 0, 0, 0, 0, 162, 0, 0, 0, 0, 0, 0, 0, 0],
        ac_vals,
    )
    .expect("ac1");

    let hmax = sampling.iter().map(|&(h, _)| h).max().unwrap_or(1) as usize;
    let vmax = sampling.iter().map(|&(_, v)| v).max().unwrap_or(1) as usize;
    let mcus_per_line = (width as usize).div_ceil(8 * hmax);
    let mcu_rows = (height as usize).div_ceil(8 * vmax);

    let mut expected_planes: Vec<Vec<[i16; 64]>> = Vec::with_capacity(4);
    for (ci, &(h, v)) in sampling.iter().enumerate() {
        let bw = mcus_per_line * (h as usize);
        let bh = mcu_rows * (v as usize);
        let mut blocks = Vec::with_capacity(bw * bh);
        for by in 0..bh {
            for bx in 0..bw {
                let mut blk = [0i16; 64];
                let ci_i16 = i16::try_from(ci).unwrap();
                let bx_i16 = i16::try_from(bx).unwrap();
                let by_i16 = i16::try_from(by).unwrap();
                // Diverse DC + low/mid/high-frequency AC including a >15 zero run (ZRL).
                blk[0] = (ci_i16 * 23 + bx_i16 * 7 - by_i16 * 11) - 18;
                blk[ZIGZAG_TO_NATURAL[1] as usize] = ((bx_i16 + by_i16 + ci_i16) % 9) - 4;
                blk[ZIGZAG_TO_NATURAL[4] as usize] = -((ci_i16 + 1) * 3);
                blk[ZIGZAG_TO_NATURAL[22] as usize] =
                    if (bx + by).is_multiple_of(2) { 5 } else { -6 };
                blocks.push(blk);
            }
        }
        expected_planes.push(blocks);
    }

    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // Adobe APP14 (12-byte payload: "Adobe", version 100, flags0=0, flags1=0, transform)
    out.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
    out.extend_from_slice(b"Adobe");
    out.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, adobe_transform]);

    // DQT: 4 distinct 8-bit quantization tables (ids 0..=3)
    let mut dqt_body = Vec::new();
    for id in 0..4u8 {
        dqt_body.push(id);
        for k in 0..64u8 {
            dqt_body.push(8u8.saturating_add(id * 6).saturating_add(k / 4));
        }
    }
    out.extend_from_slice(&[0xFF, 0xDB]);
    out.extend_from_slice(&u16::try_from(2 + dqt_body.len()).unwrap().to_be_bytes());
    out.extend_from_slice(&dqt_body);

    // SOF0: 8-bit baseline sequential, 4 components
    out.extend_from_slice(&[0xFF, 0xC0]);
    out.extend_from_slice(&(8u16 + 3 * 4).to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(4);
    for (ci, &(h, v)) in sampling.iter().enumerate() {
        out.push(comp_ids[ci]);
        out.push((h << 4) | v);
        out.push(u8::try_from(ci).unwrap());
    }

    // DHT: DC 0, DC 1, AC 0, AC 1
    let mut dht_body = Vec::new();
    for tbl in [&dc0, &dc1, &ac0, &ac1] {
        dht_body.push((tbl.class << 4) | tbl.id);
        dht_body.extend_from_slice(&tbl.counts);
        dht_body.extend_from_slice(&tbl.values);
    }
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&u16::try_from(2 + dht_body.len()).unwrap().to_be_bytes());
    out.extend_from_slice(&dht_body);

    // SOS: 4 interleaved components (Y/K use table 0, C/M or Cb/Cr use table 1)
    let table_sel: [u8; 4] = [0x00, 0x11, 0x11, 0x00];
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&(6u16 + 2 * 4).to_be_bytes());
    out.push(4);
    for ci in 0..4 {
        out.push(comp_ids[ci]);
        out.push(table_sel[ci]);
    }
    out.extend_from_slice(&[0, 63, 0]);

    // Entropy-coded scan data
    let dc_tables = [&dc0, &dc1];
    let ac_tables = [&ac0, &ac1];
    {
        let mut ew = EntropyWriter::new(&mut out);
        let mut dc_pred = [0i32; 4];
        for my in 0..mcu_rows {
            for mx in 0..mcus_per_line {
                for (ci, &(h, v)) in sampling.iter().enumerate() {
                    let bw = mcus_per_line * (h as usize);
                    let dc_tbl = dc_tables[(table_sel[ci] >> 4) as usize];
                    let ac_tbl = ac_tables[(table_sel[ci] & 0x0F) as usize];
                    for vy in 0..(v as usize) {
                        for hx in 0..(h as usize) {
                            let bx = mx * (h as usize) + hx;
                            let by = my * (v as usize) + vy;
                            let blk = &expected_planes[ci][by * bw + bx];

                            let diff = i32::from(blk[0]) - dc_pred[ci];
                            dc_pred[ci] = i32::from(blk[0]);
                            let s = magnitude_category(diff);
                            dc_tbl.encode(&mut ew, u8::try_from(s).unwrap()).unwrap();
                            ew.put_bits(mantissa_bits(diff, s), s);

                            let mut zero_run = 0u8;
                            for k in 1..64usize {
                                let c = i32::from(blk[ZIGZAG_TO_NATURAL[k] as usize]);
                                if c == 0 {
                                    zero_run += 1;
                                } else {
                                    while zero_run >= 16 {
                                        ac_tbl.encode(&mut ew, 0xF0).unwrap();
                                        zero_run -= 16;
                                    }
                                    let sz = magnitude_category(c);
                                    let rs = (zero_run << 4) | u8::try_from(sz).unwrap();
                                    ac_tbl.encode(&mut ew, rs).unwrap();
                                    ew.put_bits(mantissa_bits(c, sz), sz);
                                    zero_run = 0;
                                }
                            }
                            if zero_run > 0 {
                                ac_tbl.encode(&mut ew, 0x00).unwrap();
                            }
                        }
                    }
                }
            }
        }
        let rem = ew.bits_to_byte_boundary();
        let pad = Padding {
            nbits: u8::try_from(rem).unwrap(),
            bits: if rem == 0 {
                0
            } else {
                u8::try_from((1u32 << rem) - 1).unwrap()
            },
        };
        ew.flush_padding(pad).unwrap();
    }

    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    (out, expected_planes)
}

#[test]
fn roundtrip_baseline_four_component_cmyk_and_ycck_is_bit_exact() {
    let cases = [
        // CMYK 4:4:4 with Adobe APP14 transform = 0 (4 blocks/MCU)
        (
            "cmyk_444",
            25u16,
            19u16,
            [(1, 1), (1, 1), (1, 1), (1, 1)],
            *b"CMYK",
            0u8,
        ),
        // YCCK 4:2:0 with Adobe APP14 transform = 2 (10 blocks/MCU: 2x2 Y, 1x1 Cb, 1x1 Cr, 2x2 K)
        (
            "ycck_420",
            37u16,
            29u16,
            [(2, 2), (1, 1), (1, 1), (2, 2)],
            [1, 2, 3, 4],
            2u8,
        ),
    ];

    for (name, width, height, sampling, ids, transform) in cases {
        let (original, expected_planes) =
            build_four_component_jpeg(width, height, sampling, ids, transform);
        let parsed = parse(&original).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let reemitted = serialize(&parsed).unwrap_or_else(|e| panic!("serialize {name}: {e}"));
        assert_eq!(
            reemitted, original,
            "{name}: serialize(parse(jpeg)) must equal original byte-for-byte"
        );

        let frame = parsed.frame.as_ref().expect("frame");
        assert_eq!((frame.width, frame.height), (width, height));
        assert_eq!(frame.components.len(), 4, "{name}: 4 components");
        assert_eq!(
            parsed.planes.len(),
            4,
            "{name}: 4 decoded coefficient planes"
        );
        for (ci, plane) in parsed.planes.iter().enumerate() {
            assert_eq!(
                plane.blocks, expected_planes[ci],
                "{name}: component {ci} DCT coefficients must match"
            );
        }
        let adobe_tf = parsed.segments.iter().find_map(|seg| match seg {
            jpxl_jpeg::Segment::App(a) if a.code == 0xEE && a.payload.starts_with(b"Adobe") => {
                a.payload.last().copied()
            }
            _ => None,
        });
        assert_eq!(
            adobe_tf,
            Some(transform),
            "{name}: Adobe APP14 transform byte must be preserved"
        );
    }
}

#[test]
fn preserves_0xff_fill_bytes_before_markers_and_eoi_byte_exact() {
    let base = fixture("base_420.jpg");
    // Inject T.81 B.1.1.2 extra 0xFF fill bytes before DQT, SOF0, DHT, SOS,
    // AND immediately before EOI (right after the entropy-coded segment).
    let mut with_fill = Vec::with_capacity(base.len() + 32);
    with_fill.extend_from_slice(&base[..2]); // SOI
    let mut pos = 2usize;
    let mut injected_counts = Vec::new();
    while pos < base.len() {
        assert_eq!(base[pos], 0xFF, "expected marker prefix at {pos}");
        let code = base[pos + 1];
        if code == 0xDA {
            // 2 fill bytes before SOS, plus 3 fill bytes before EOI at the end.
            with_fill.extend_from_slice(&[0xFF, 0xFF]);
            injected_counts.push(2usize);
            assert_eq!(&base[base.len() - 2..], &[0xFF, 0xD9]);
            with_fill.extend_from_slice(&base[pos..base.len() - 2]);
            with_fill.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
            injected_counts.push(3usize);
            with_fill.extend_from_slice(&[0xFF, 0xD9]);
            break;
        }
        let seg_len = u16::from_be_bytes([base[pos + 2], base[pos + 3]]) as usize;
        let end = pos + 2 + seg_len;
        let extra = match code {
            0xDB => 1,
            0xC0 => 4,
            0xC4 => 2,
            _ => 0,
        };
        if extra > 0 {
            with_fill.resize(with_fill.len() + extra, 0xFF);
            injected_counts.push(extra);
        }
        with_fill.extend_from_slice(&base[pos..end]);
        pos = end;
    }

    let parsed = parse(&with_fill).expect("parse JPEG with 0xFF fill bytes");
    let captured_fills: Vec<usize> = parsed
        .segments
        .iter()
        .filter_map(|s| match s {
            jpxl_jpeg::Segment::Fill(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(
        captured_fills, injected_counts,
        "every T.81 B.1.1.2 fill run (including before EOI) must be captured"
    );

    let reemitted = serialize(&parsed).expect("serialize JPEG with 0xFF fill bytes");
    assert_eq!(
        reemitted, with_fill,
        "serialize(parse(jpeg)) must preserve all 0xFF fill bytes identically"
    );
}
