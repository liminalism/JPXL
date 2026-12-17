// SPDX-License-Identifier: MIT
//! End-to-end regression tests for `jpxl_decode::reconstruct_jpeg` and pixel
//! `jpxl_decode::decode` on `cjxl --lossless_jpeg=1` containers covering:
//!
//! 1. 3-component non-YCbCr RGB JPEGs (`!do_ycbcr`, DC bias `-floor(1024 / Q0)`).
//! 2. Redundant `v_samp=2` / `h_samp=2` MCU padding (ISO/IEC 18181-1 §F.2).
//! 3. `0xFF` fill bytes before JPEG markers (T.81 §B.1.1.2 / Part 2 Annex A.11).

#![allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "integration test builds synthetic small fixed-size JPEG fixtures and narrows bounded counts/categories"
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use jpxl_core::limits::Limits;
use jpxl_jpeg::bitio::EntropyWriter;
use jpxl_jpeg::coeff::{magnitude_category, mantissa_bits};
use jpxl_jpeg::frame::{FrameComponent, FrameHeader};
use jpxl_jpeg::huffman::HuffmanTable;
use jpxl_jpeg::marker::SofKind;
use jpxl_jpeg::units::{ComponentId, ZIGZAG_TO_NATURAL};

fn cjxl_bin() -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle-bin/cjxl.exe");
    p.exists().then_some(p)
}

fn std_huff_tables() -> (HuffmanTable, HuffmanTable) {
    let dc0 = HuffmanTable::new(
        0,
        0,
        [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        (0u8..12).collect(),
    )
    .expect("dc0");
    let ac0 = HuffmanTable::new(
        1,
        0,
        [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
        vec![
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
            0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1,
            0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18,
            0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
            0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57,
            0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
            0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92,
            0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
            0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
            0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8,
            0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2,
            0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
        ],
    )
    .expect("ac0");
    (dc0, ac0)
}

fn make_test_jpeg(
    width: u16,
    height: u16,
    rgb: bool,
    sampling: [(u8, u8); 3],
    q0: u8,
    fill_bytes: usize,
) -> Vec<u8> {
    let (dc0, ac0) = std_huff_tables();
    let cids = if rgb { *b"RGB" } else { [1, 2, 3] };
    let frame = FrameHeader {
        kind: SofKind::BaselineSequential,
        code: 0xC0,
        precision: 8,
        height,
        width,
        components: (0..3)
            .map(|ci| FrameComponent {
                id: ComponentId(cids[ci]),
                h: sampling[ci].0,
                v: sampling[ci].1,
                quant_id: 0,
            })
            .collect(),
    };
    let geom = frame.geometry().expect("geom");

    let mut out = vec![0xFF, 0xD8];
    if rgb {
        out.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
        out.extend_from_slice(b"Adobe");
        out.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00]);
    } else {
        let app0 = [b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0];
        out.extend_from_slice(&[0xFF, 0xE0]);
        out.extend_from_slice(&((app0.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app0);
    }

    out.resize(out.len() + fill_bytes, 0xFF);
    let mut dqt = vec![0u8; 65];
    dqt[0] = 0;
    dqt[1] = q0;
    for slot in dqt.iter_mut().skip(2) {
        *slot = 16;
    }
    out.extend_from_slice(&[0xFF, 0xDB]);
    out.extend_from_slice(&((dqt.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&dqt);

    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(3);
    for fc in &frame.components {
        out.push(fc.id.0);
        out.push((fc.h << 4) | fc.v);
        out.push(fc.quant_id);
    }

    let mut dht_body = Vec::new();
    for ht in [&dc0, &ac0] {
        dht_body.push((ht.class << 4) | ht.id);
        dht_body.extend_from_slice(&ht.counts);
        dht_body.extend_from_slice(&ht.values);
    }
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&((dht_body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&dht_body);

    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, cids[0], 0x00, cids[1], 0x00, cids[2], 0x00, 0, 63, 0,
    ]);

    let num_mcus = geom.mcus_per_line * geom.mcu_rows;
    {
        let mut ew = EntropyWriter::new(&mut out);
        let mut dc_pred = [0i32; 3];
        for mcu in 0..num_mcus {
            let mx = mcu % geom.mcus_per_line;
            let my = mcu / geom.mcus_per_line;
            for (ci, fc) in frame.components.iter().enumerate() {
                for vv in 0..usize::from(fc.v) {
                    for hh in 0..usize::from(fc.h) {
                        let bx = mx * usize::from(fc.h) + hh;
                        let by = my * usize::from(fc.v) + vv;
                        let dc = (((bx * 5 + by * 7 + ci * 11) % 15) as i32) - 7;
                        let diff = dc - dc_pred[ci];
                        dc_pred[ci] = dc;
                        let cat = magnitude_category(diff);
                        dc0.encode(&mut ew, cat as u8).expect("dc");
                        if cat > 0 {
                            ew.put_bits(mantissa_bits(diff, cat), cat);
                        }
                        let mut blk = [0i32; 64];
                        blk[1] = if (bx + by).is_multiple_of(2) { 2 } else { -1 };
                        blk[8] = if (bx + ci).is_multiple_of(3) { -2 } else { 0 };
                        let mut run = 0u8;
                        for k in 1..64 {
                            let v = blk[usize::from(ZIGZAG_TO_NATURAL[k])];
                            if v == 0 {
                                run += 1;
                            } else {
                                let c = magnitude_category(v);
                                ac0.encode(&mut ew, (run << 4) | (c as u8)).expect("ac");
                                ew.put_bits(mantissa_bits(v, c), c);
                                run = 0;
                            }
                        }
                        if run > 0 {
                            ac0.encode(&mut ew, 0x00).expect("eob");
                        }
                    }
                }
            }
        }
        let rem = ew.bits_to_byte_boundary();
        if rem > 0 {
            ew.put_bits((1u32 << rem) - 1, rem);
        }
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn reconstruct_and_decode_cjxl_for_rgb_redundant_sampling_and_fill_bytes() {
    let Some(cjxl) = cjxl_bin() else {
        eprintln!("skipping cjxl oracle test: cjxl.exe not found");
        return;
    };
    let tmp = std::env::temp_dir().join("jpxl_e2e_jpeg_reconstruct");
    let _ = std::fs::create_dir_all(&tmp);

    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "bug1_rgb_q5",
            make_test_jpeg(16, 16, true, [(1, 1); 3], 5, 0),
        ),
        (
            "bug1_rgb_q9",
            make_test_jpeg(25, 19, true, [(1, 1); 3], 9, 0),
        ),
        (
            "bug2_vsamp2_16x8",
            make_test_jpeg(16, 8, false, [(1, 2), (1, 2), (1, 2)], 8, 0),
        ),
        (
            "bug2_vsamp2_16x17",
            make_test_jpeg(16, 17, false, [(1, 2), (1, 2), (1, 2)], 8, 0),
        ),
        (
            "bug2_vsamp2_422_319x241",
            make_test_jpeg(319, 241, false, [(2, 2), (1, 2), (1, 2)], 8, 0),
        ),
        (
            "bug2_hsamp2_8x16",
            make_test_jpeg(8, 16, false, [(2, 1), (2, 1), (2, 1)], 8, 0),
        ),
        (
            "bug2_hsamp2_17x16",
            make_test_jpeg(17, 16, false, [(2, 1), (2, 1), (2, 1)], 8, 0),
        ),
        (
            "bug2_hsamp2_440_241x319",
            make_test_jpeg(241, 319, false, [(2, 2), (2, 1), (2, 1)], 8, 0),
        ),
        (
            "bug3_ff_fill",
            make_test_jpeg(16, 16, false, [(2, 2), (1, 1), (1, 1)], 8, 4),
        ),
    ];

    for (label, orig_jpg) in &cases {
        let in_p = tmp.join(format!("{label}.jpg"));
        let jxl_p = tmp.join(format!("{label}.jxl"));
        std::fs::write(&in_p, orig_jpg).expect("write jpg");
        let st = Command::new(&cjxl)
            .arg(&in_p)
            .arg(&jxl_p)
            .arg("--lossless_jpeg=1")
            .output()
            .expect("spawn cjxl");
        assert!(
            st.status.success(),
            "{label}: cjxl failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let jxl = std::fs::read(&jxl_p).expect("read jxl");

        // 1. Lossless JPEG reconstruction must match original byte-for-byte.
        let recon = jpxl_decode::reconstruct_jpeg(&jxl, &Limits::relaxed())
            .unwrap_or_else(|e| panic!("{label}: reconstruct_jpeg failed: {e}"));
        assert_eq!(
            recon, *orig_jpg,
            "{label}: reconstruct_jpeg must be byte-exact"
        );

        // 2. Full pixel decode must also succeed cleanly!
        let img = jpxl_decode::decode(&jxl, &Limits::relaxed())
            .unwrap_or_else(|e| panic!("{label}: pixel decode failed: {e}"));
        assert!(img.width > 0 && img.height > 0);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
