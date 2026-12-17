// SPDX-License-Identifier: MIT
//! End-to-end regression tests for lossless JPEG-1 recompression
//! (`jpxl_encode::recompress_jpeg`), covering:
//!
//! 1. 3-component non-YCbCr RGB JPEGs (`!do_ycbcr`, DC bias `+floor(1024 / Q0)`).
//! 2. Redundant `v_samp=2` / `h_samp=2` MCU padding (ISO/IEC 18181-1 §F.2).
//! 3. `0xFF` fill bytes before JPEG markers including `EOI` (T.81 §B.1.1.2).

#![allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "integration test builds synthetic small fixed-size JPEG fixtures and narrows bounded counts/categories"
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use jpxl_core::limits::Limits;
use jpxl_encode::recompress_jpeg;
use jpxl_jpeg::bitio::EntropyWriter;
use jpxl_jpeg::coeff::{magnitude_category, mantissa_bits};
use jpxl_jpeg::frame::{FrameComponent, FrameHeader};
use jpxl_jpeg::huffman::HuffmanTable;
use jpxl_jpeg::marker::SofKind;
use jpxl_jpeg::quant::QuantTable;
use jpxl_jpeg::segment::ComponentPlane;
use jpxl_jpeg::units::{ComponentId, ZIGZAG_TO_NATURAL};

fn oracle_bin(name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/oracle-bin")
        .join(name);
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

#[derive(Clone, Copy)]
struct SynthConfig<'a> {
    width: u16,
    height: u16,
    rgb: bool,
    adobe_app14: Option<u8>,
    cids: [u8; 3],
    sampling: [(u8, u8); 3],
    q0_per_comp: [u16; 3],
    dri: Option<u16>,
    fill_before_dqt: usize,
    fill_before_sof: usize,
    fill_before_sos: usize,
    fill_before_eoi: usize,
    label: &'a str,
}

fn build_synth_jpeg(cfg: SynthConfig<'_>) -> Vec<u8> {
    let (dc0, ac0) = std_huff_tables();
    let is_16bit = cfg.q0_per_comp.iter().any(|&q| q > 255);
    let sof_code = if is_16bit { 0xC1 } else { 0xC0 };
    let sof_kind = if is_16bit {
        SofKind::ExtendedSequential
    } else {
        SofKind::BaselineSequential
    };

    // Deduplicate DQT tables by Q0 value.
    let mut dqt_tables: Vec<QuantTable> = Vec::new();
    let mut comp_q_ids = [0u8; 3];
    for (ci, &q0) in cfg.q0_per_comp.iter().enumerate() {
        if let Some(pos) = dqt_tables.iter().position(|t| t.values[0] == q0) {
            comp_q_ids[ci] = pos as u8;
        } else {
            let id = dqt_tables.len() as u8;
            let mut vals = [16u16; 64];
            vals[0] = q0;
            dqt_tables.push(QuantTable {
                id,
                precision: u8::from(q0 > 255),
                values: vals,
            });
            comp_q_ids[ci] = id;
        }
    }

    let frame = FrameHeader {
        kind: sof_kind,
        code: sof_code,
        precision: 8,
        height: cfg.height,
        width: cfg.width,
        components: (0..3)
            .map(|ci| FrameComponent {
                id: ComponentId(cfg.cids[ci]),
                h: cfg.sampling[ci].0,
                v: cfg.sampling[ci].1,
                quant_id: comp_q_ids[ci],
            })
            .collect(),
    };
    let geom = frame.geometry().expect("geom");

    let mut planes = Vec::new();
    for (ci, fc) in frame.components.iter().enumerate() {
        let bw = geom.mcus_per_line * usize::from(fc.h);
        let bh = geom.mcu_rows * usize::from(fc.v);
        let q0 = i32::from(cfg.q0_per_comp[ci]);
        // Keep spatial pixel values safely within [32, 224] across all Q0 values
        // so DC + level shift doesn't clip and renders cleanly.
        let max_dc = (512 / q0).clamp(1, 30) as i16;
        let mut blocks = Vec::with_capacity(bw * bh);
        for by in 0..bh {
            for bx in 0..bw {
                let mut blk = [0i16; 64];
                let raw_dc = (((bx * 7 + by * 11 + ci * 13) % 19) as i16) - 9;
                blk[0] = raw_dc.clamp(-max_dc, max_dc);
                if cfg.rgb {
                    // Add a distinct per-channel DC offset so R/G/B differences
                    // are clearly visible in pixel decode checks.
                    let chan_off = match ci {
                        0 => (256 / q0).clamp(0, 20) as i16,
                        1 => 0,
                        _ => -((256 / q0).clamp(0, 20) as i16),
                    };
                    blk[0] = blk[0].saturating_add(chan_off);
                }
                blk[1] = (((bx + by + ci) % 7) as i16) - 3;
                blk[8] = (((bx * 3 + by) % 5) as i16) - 2;
                blk[9] = if (bx + by).is_multiple_of(2) { 1 } else { -1 };
                blocks.push(blk);
            }
        }
        planes.push(ComponentPlane {
            id: fc.id,
            h: fc.h,
            v: fc.v,
            blocks_per_line: bw,
            block_rows: bh,
            blocks,
        });
    }

    let mut out = vec![0xFF, 0xD8];
    if let Some(tf) = cfg.adobe_app14 {
        out.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
        out.extend_from_slice(b"Adobe");
        out.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, tf]);
    } else if !cfg.rgb {
        let app0 = [b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0];
        out.extend_from_slice(&[0xFF, 0xE0]);
        out.extend_from_slice(&((app0.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app0);
    }

    out.resize(out.len() + cfg.fill_before_dqt, 0xFF);
    let mut dqt_body = Vec::new();
    for qt in &dqt_tables {
        dqt_body.push((qt.precision << 4) | qt.id);
        if qt.precision == 0 {
            for &v in &qt.values {
                dqt_body.push(v as u8);
            }
        } else {
            for &v in &qt.values {
                dqt_body.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    out.extend_from_slice(&[0xFF, 0xDB]);
    out.extend_from_slice(&((dqt_body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&dqt_body);

    out.resize(out.len() + cfg.fill_before_sof, 0xFF);
    out.extend_from_slice(&[0xFF, sof_code]);
    out.extend_from_slice(&(8 + 3 * frame.components.len() as u16).to_be_bytes());
    out.push(8);
    out.extend_from_slice(&cfg.height.to_be_bytes());
    out.extend_from_slice(&cfg.width.to_be_bytes());
    out.push(frame.components.len() as u8);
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

    if let Some(ri) = cfg.dri {
        out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        out.extend_from_slice(&ri.to_be_bytes());
    }

    out.resize(out.len() + cfg.fill_before_sos, 0xFF);
    out.extend_from_slice(&[
        0xFF,
        0xDA,
        0x00,
        0x0C,
        3,
        cfg.cids[0],
        0x00,
        cfg.cids[1],
        0x00,
        cfg.cids[2],
        0x00,
        0,
        63,
        0,
    ]);

    let num_mcus = geom.mcus_per_line * geom.mcu_rows;
    let ri = cfg.dri.map_or(0usize, usize::from);
    {
        let mut ew = EntropyWriter::new(&mut out);
        let mut dc_pred = [0i32; 3];
        let mut rst_idx = 0u8;
        for mcu in 0..num_mcus {
            if ri != 0 && mcu != 0 && mcu.is_multiple_of(ri) {
                let need = ew.bits_to_byte_boundary();
                if need > 0 {
                    ew.put_bits((1u32 << need) - 1, need);
                }
                ew.write_aligned_bytes(&[0xFF, 0xD0 + (rst_idx & 7)])
                    .expect("rst");
                rst_idx = rst_idx.wrapping_add(1);
                dc_pred = [0; 3];
            }
            let mx = mcu % geom.mcus_per_line;
            let my = mcu / geom.mcus_per_line;
            for (ci, fc) in frame.components.iter().enumerate() {
                for vv in 0..usize::from(fc.v) {
                    for hh in 0..usize::from(fc.h) {
                        let blk = planes[ci]
                            .block(mx * usize::from(fc.h) + hh, my * usize::from(fc.v) + vv)
                            .expect("blk");
                        let diff = i32::from(blk[0]) - dc_pred[ci];
                        dc_pred[ci] = i32::from(blk[0]);
                        let cat = magnitude_category(diff);
                        dc0.encode(&mut ew, cat as u8).expect("dc");
                        if cat > 0 {
                            ew.put_bits(mantissa_bits(diff, cat), cat);
                        }
                        let mut run = 0u8;
                        for k in 1..64 {
                            let v = i32::from(blk[usize::from(ZIGZAG_TO_NATURAL[k])]);
                            if v == 0 {
                                run += 1;
                            } else {
                                while run >= 16 {
                                    ac0.encode(&mut ew, 0xF0).expect("zrl");
                                    run -= 16;
                                }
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
        let need = ew.bits_to_byte_boundary();
        if need > 0 {
            ew.put_bits((1u32 << need) - 1, need);
        }
    }

    out.resize(out.len() + cfg.fill_before_eoi, 0xFF);
    out.extend_from_slice(&[0xFF, 0xD9]);
    let _ = cfg.label;
    out
}

fn assert_pixels_match_djxl_ppm(
    label: &str,
    jxl_bytes: &[u8],
    decoded: &jpxl_decode::DecodedImage,
    djxl: &Path,
    tmp: &Path,
) {
    let jxl_p = tmp.join(format!("{label}_pix.jxl"));
    let ppm_p = tmp.join(format!("{label}_pix.ppm"));
    std::fs::write(&jxl_p, jxl_bytes).expect("write jxl");
    let st = Command::new(djxl)
        .arg(&jxl_p)
        .arg(&ppm_p)
        .output()
        .expect("djxl ppm");
    assert!(
        st.status.success(),
        "{label}: djxl ppm decode failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let ppm = std::fs::read(&ppm_p).expect("read ppm");
    let mut nl = 0usize;
    let mut header_end = 0usize;
    for (i, &b) in ppm.iter().enumerate() {
        if b == b'\n' {
            nl += 1;
            if nl == 3 {
                header_end = i + 1;
                break;
            }
        }
    }
    let djxl_rgb = &ppm[header_end..];
    let npix = (decoded.width as usize) * (decoded.height as usize);
    assert_eq!(
        djxl_rgb.len(),
        npix * 3,
        "{label}: djxl PPM size mismatch with decoded {}x{}",
        decoded.width,
        decoded.height
    );
    let mut max_u8_diff = 0i32;
    for i in 0..npix {
        for c in 0..3 {
            let o = i32::from(djxl_rgb[i * 3 + c]);
            let q = decoded.planes[c].samples[i];
            max_u8_diff = max_u8_diff.max((o - q).abs());
        }
    }
    assert!(
        max_u8_diff <= 1,
        "{label}: jpxl pixel decode vs djxl PPM max_u8_diff={max_u8_diff}"
    );
}

fn verify_bidirectional_byte_exact(label: &str, orig_jpg: &[u8], tmp: &Path) {
    // 1. jpxl encode -> jpxl reconstruct (byte-exact)
    let our_jxl = recompress_jpeg(orig_jpg)
        .unwrap_or_else(|e| panic!("{label}: recompress_jpeg failed: {e}"));
    let our_recon = jpxl_decode::reconstruct_jpeg(&our_jxl, &Limits::relaxed())
        .unwrap_or_else(|e| panic!("{label}: reconstruct_jpeg(our_jxl) failed: {e}"));
    assert_eq!(our_recon, orig_jpg, "{label}: jpxl -> jpxl mismatch");

    // 2. jpxl encode -> jpxl pixel decode succeeds
    let our_pixels = jpxl_decode::decode(&our_jxl, &Limits::relaxed())
        .unwrap_or_else(|e| panic!("{label}: decode(our_jxl) failed: {e}"));
    assert!(our_pixels.width > 0 && our_pixels.height > 0);

    // 3. jpxl encode -> djxl reconstruct (byte-exact) + djxl pixel parity
    if let Some(djxl) = oracle_bin("djxl.exe") {
        let jxl_p = tmp.join(format!("{label}_ours.jxl"));
        let jpg_p = tmp.join(format!("{label}_djxl.jpg"));
        std::fs::write(&jxl_p, &our_jxl).expect("write our jxl");
        let out = Command::new(&djxl)
            .arg(&jxl_p)
            .arg(&jpg_p)
            .output()
            .expect("spawn djxl");
        assert!(
            out.status.success(),
            "{label}: djxl failed on our JXL: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let djxl_jpg = std::fs::read(&jpg_p).expect("read djxl jpg");
        assert_eq!(djxl_jpg, orig_jpg, "{label}: jpxl -> djxl mismatch");

        assert_pixels_match_djxl_ppm(&format!("{label}_ours"), &our_jxl, &our_pixels, &djxl, tmp);
    }

    // 4. cjxl --lossless_jpeg=1 -> jpxl reconstruct (byte-exact) + pixel decode parity
    if let Some(cjxl) = oracle_bin("cjxl.exe") {
        let in_p = tmp.join(format!("{label}_in.jpg"));
        let cjxl_p = tmp.join(format!("{label}_cjxl.jxl"));
        std::fs::write(&in_p, orig_jpg).expect("write orig jpg");
        let out = Command::new(&cjxl)
            .arg(&in_p)
            .arg(&cjxl_p)
            .arg("--lossless_jpeg=1")
            .output()
            .expect("spawn cjxl");
        assert!(
            out.status.success(),
            "{label}: cjxl failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let cjxl_bytes = std::fs::read(&cjxl_p).expect("read cjxl jxl");
        let recon_from_cjxl = jpxl_decode::reconstruct_jpeg(&cjxl_bytes, &Limits::relaxed())
            .unwrap_or_else(|e| panic!("{label}: reconstruct_jpeg(cjxl) failed: {e}"));
        assert_eq!(recon_from_cjxl, orig_jpg, "{label}: cjxl -> jpxl mismatch");

        let cjxl_pixels = jpxl_decode::decode(&cjxl_bytes, &Limits::relaxed())
            .unwrap_or_else(|e| panic!("{label}: decode(cjxl) failed: {e}"));
        assert_eq!(
            (our_pixels.width, our_pixels.height),
            (cjxl_pixels.width, cjxl_pixels.height),
            "{label}: pixel decode dimensions differ"
        );
        if let Some(djxl) = oracle_bin("djxl.exe") {
            assert_pixels_match_djxl_ppm(
                &format!("{label}_cjxl"),
                &cjxl_bytes,
                &cjxl_pixels,
                &djxl,
                tmp,
            );
        }
        // Mean pixel value between our JXL and cjxl's JXL must agree closely
        // (rules out any ±0.5 / ±128 level shift; small per-pixel diffs come
        // solely from cjxl enabling CfL/adaptive-LF-smoothing for pixel display).
        let our_fp = our_pixels.float_planes.as_ref().expect("our float_planes");
        let cjxl_fp = cjxl_pixels
            .float_planes
            .as_ref()
            .expect("cjxl float_planes");
        for (c, (a, b)) in our_fp.iter().zip(cjxl_fp).enumerate() {
            let mean_a: f64 = a.samples.iter().map(|&v| f64::from(v)).sum::<f64>()
                / (a.samples.len().max(1) as f64);
            let mean_b: f64 = b.samples.iter().map(|&v| f64::from(v)).sum::<f64>()
                / (b.samples.len().max(1) as f64);
            assert!(
                (mean_a - mean_b).abs() < 0.02,
                "{label} ch{c}: mean pixel level mismatch (ours={mean_a:.4} vs cjxl={mean_b:.4})"
            );
        }
    }
}

#[test]
fn bug1_rgb3_non_ycbcr_dc_level_shift_bidirectional_across_q0() {
    let tmp = std::env::temp_dir().join("jpxl_e2e_bug1_rgb3");
    let _ = std::fs::create_dir_all(&tmp);

    // Include Q0 values where floor(1024/Q0) != round(1024/Q0): 5, 9, 13, 19, 65, 129, 1025.
    let cases = [
        SynthConfig {
            width: 16,
            height: 16,
            rgb: true,
            adobe_app14: Some(0),
            cids: *b"RGB",
            sampling: [(1, 1); 3],
            q0_per_comp: [5, 5, 5],
            dri: None,
            fill_before_dqt: 0,
            fill_before_sof: 0,
            fill_before_sos: 0,
            fill_before_eoi: 0,
            label: "rgb_q5_adobe",
        },
        SynthConfig {
            width: 16,
            height: 16,
            rgb: true,
            adobe_app14: None,
            cids: *b"RGB",
            sampling: [(1, 1); 3],
            q0_per_comp: [9, 13, 19],
            dri: None,
            fill_before_dqt: 0,
            fill_before_sof: 0,
            fill_before_sos: 0,
            fill_before_eoi: 0,
            label: "rgb_q9_13_19_cids_only",
        },
        SynthConfig {
            width: 16,
            height: 16,
            rgb: true,
            adobe_app14: Some(0),
            cids: [1, 2, 3],
            sampling: [(1, 1); 3],
            q0_per_comp: [65, 129, 255],
            dri: None,
            fill_before_dqt: 0,
            fill_before_sof: 0,
            fill_before_sos: 0,
            fill_before_eoi: 0,
            label: "rgb_q65_129_255_adobe_123",
        },
        SynthConfig {
            width: 16,
            height: 16,
            rgb: true,
            adobe_app14: Some(0),
            cids: *b"RGB",
            sampling: [(1, 1); 3],
            q0_per_comp: [300, 1025, 16],
            dri: None,
            fill_before_dqt: 0,
            fill_before_sof: 0,
            fill_before_sos: 0,
            fill_before_eoi: 0,
            label: "rgb_q16bit_300_1025_16",
        },
        SynthConfig {
            width: 257,
            height: 259,
            rgb: true,
            adobe_app14: Some(0),
            cids: *b"RGB",
            sampling: [(1, 1); 3],
            q0_per_comp: [5, 6, 7],
            dri: Some(13),
            fill_before_dqt: 0,
            fill_before_sof: 0,
            fill_before_sos: 0,
            fill_before_eoi: 0,
            label: "rgb_multigroup_257x259_dri13",
        },
    ];

    for cfg in cases {
        let jpg = build_synth_jpeg(cfg);
        verify_bidirectional_byte_exact(cfg.label, &jpg, &tmp);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn bug2_redundant_vsamp2_and_hsamp2_mcu_padding_bidirectional() {
    let tmp = std::env::temp_dir().join("jpxl_e2e_bug2_redundant_samp");
    let _ = std::fs::create_dir_all(&tmp);

    let cases = [
        // Vertical redundant v_samp=2 across all components (ffmpeg yuvj444p: 1x2, 1x2, 1x2)
        ("vsamp2_all_16x8", 16, 8, [(1, 2), (1, 2), (1, 2)]),
        ("vsamp2_all_16x17", 16, 17, [(1, 2), (1, 2), (1, 2)]),
        ("vsamp2_all_257x193", 257, 193, [(1, 2), (1, 2), (1, 2)]),
        // Vertical redundant v_samp=2 with 4:2:2 horizontal (ffmpeg yuvj422p: 2x2, 1x2, 1x2)
        ("vsamp2_422_319x241", 319, 241, [(2, 2), (1, 2), (1, 2)]),
        // Symmetric horizontal redundant h_samp=2 across all components (2x1, 2x1, 2x1)
        ("hsamp2_all_8x16", 8, 16, [(2, 1), (2, 1), (2, 1)]),
        ("hsamp2_all_17x16", 17, 16, [(2, 1), (2, 1), (2, 1)]),
        ("hsamp2_all_193x257", 193, 257, [(2, 1), (2, 1), (2, 1)]),
        // Symmetric horizontal redundant h_samp=2 with 4:4:0 vertical (2x2, 2x1, 2x1)
        ("hsamp2_440_241x319", 241, 319, [(2, 2), (2, 1), (2, 1)]),
        // Both redundant (2x2, 2x2, 2x2)
        ("hvsamp2_all_17x17", 17, 17, [(2, 2), (2, 2), (2, 2)]),
    ];

    for (label, width, height, sampling) in cases {
        let jpg = build_synth_jpeg(SynthConfig {
            width,
            height,
            rgb: false,
            adobe_app14: None,
            cids: [1, 2, 3],
            sampling,
            q0_per_comp: [8, 16, 16],
            dri: None,
            fill_before_dqt: 0,
            fill_before_sof: 0,
            fill_before_sos: 0,
            fill_before_eoi: 0,
            label,
        });
        verify_bidirectional_byte_exact(label, &jpg, &tmp);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn bug3_0xff_fill_bytes_before_markers_and_eoi_bidirectional() {
    let tmp = std::env::temp_dir().join("jpxl_e2e_bug3_ff_fill");
    let _ = std::fs::create_dir_all(&tmp);

    let cases = [
        ("ff_fill_single_dqt", 16, 16, 1, 0, 0, 0),
        ("ff_fill_all_markers_and_eoi", 33, 29, 3, 2, 4, 5),
        ("ff_fill_multigroup_257x193", 257, 193, 3, 3, 2, 1),
    ];

    for (label, width, height, f_dqt, f_sof, f_sos, f_eoi) in cases {
        let jpg = build_synth_jpeg(SynthConfig {
            width,
            height,
            rgb: false,
            adobe_app14: None,
            cids: [1, 2, 3],
            sampling: [(2, 2), (1, 1), (1, 1)],
            q0_per_comp: [16, 17, 17],
            dri: None,
            fill_before_dqt: f_dqt,
            fill_before_sof: f_sof,
            fill_before_sos: f_sos,
            fill_before_eoi: f_eoi,
            label,
        });
        verify_bidirectional_byte_exact(label, &jpg, &tmp);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn sweep_corpus_repros_pass_bidirectional_byte_exact_when_present() {
    let sweep_root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.agent/scratch/jpeg_sweep");
    if !sweep_root.exists() {
        return;
    }
    let tmp = std::env::temp_dir().join("jpxl_e2e_sweep_repros");
    let _ = std::fs::create_dir_all(&tmp);

    let files = [
        ("repro_bug1", "minimal_repros/repro_bug1_rgb3_16x16.jpg"),
        (
            "repro_bug2_16x8",
            "minimal_repros/repro_bug2_ffmpeg_1x2_16x8.jpg",
        ),
        (
            "repro_bug2_16x17",
            "minimal_repros/repro_bug2_ffmpeg_1x2_16x17.jpg",
        ),
        (
            "repro_bug2_16x24",
            "minimal_repros/repro_bug2_ffmpeg_1x2_16x24.jpg",
        ),
        ("repro_bug3", "minimal_repros/repro_bug3_ff_fill_16x16.jpg"),
        ("gen_32_rgb3_base", "gen/32_rgb3_keep_rgb_base.jpg"),
        ("gen_33_rgb3_prog", "gen/33_rgb3_keep_rgb_prog.jpg"),
        ("gen_34_rgb3_dri_opt", "gen/34_rgb3_keep_rgb_dri_opt.jpg"),
        ("gen_36_adobe_rgb", "gen/36_adobe_app14_rgb_cids.jpg"),
        ("gen_08_ffmpeg_422_odd", "gen/08_ffmpeg_2x2_1x2_odd_opt.jpg"),
        ("gen_71_ffmpeg_444_odd", "gen/71_ffmpeg_444_odd.jpg"),
        ("gen_52_ff_fill", "gen/52_edge_ff_fill_bytes.jpg"),
    ];

    for (label, rel) in files {
        let p = sweep_root.join(rel);
        if !p.exists() {
            continue;
        }
        let orig_jpg = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        verify_bidirectional_byte_exact(label, &orig_jpg, &tmp);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
