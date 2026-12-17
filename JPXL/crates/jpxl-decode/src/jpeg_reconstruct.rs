// SPDX-License-Identifier: MIT
//! Lossless JPEG bitstream reconstruction from Part 2 `jbrd` + VarDCT
//! codestream (ISO/IEC 18181-2 §9.11 Tables 11–18 and Annex A).

// Fixed 3-channel, 4-table, 17-count and 64-coefficient arrays are indexed by
// wire-bounded indices checked at parse time, and small `read_bits(1..=16)`
// values narrow cleanly to `u8`/`u16`. Dynamic slices use `.get()`.
#![allow(clippy::indexing_slicing, clippy::cast_possible_truncation)]

use jpxl_bitstream::{BitReader, U32Dist, U32Spec, read_bool, read_u32};
use jpxl_core::JpxlError;
use jpxl_core::limits::{AllocGuard, Limits};
use jpxl_jpeg::bitio::EntropyWriter;
use jpxl_jpeg::coeff::{magnitude_category, mantissa_bits};
use jpxl_jpeg::frame::{FrameComponent, FrameHeader as JpegFrameHeader};
use jpxl_jpeg::huffman::HuffmanTable;
use jpxl_jpeg::marker::SofKind;
use jpxl_jpeg::scan::{ScanComponent, ScanHeader};
use jpxl_jpeg::units::{ComponentId, ZIGZAG_TO_NATURAL};

use crate::container::{BoxTree, brotli_decompress_metered, is_container};
use crate::decode::decode_vardct_for_jpeg;
use crate::error::{DecodeError, Result};

// ---------------------------------------------------------------------------
// ISO/IEC 18181-2 §9.11 Tables 11–18 U32 distributions
// ---------------------------------------------------------------------------

const NUM_HUFF_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(4),
    U32Dist::BitsOffset { bits: 3, offset: 2 },
    U32Dist::BitsOffset {
        bits: 4,
        offset: 10,
    },
    U32Dist::BitsOffset {
        bits: 6,
        offset: 26,
    },
]);

const TAIL_DATA_LEN_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::BitsOffset { bits: 8, offset: 1 },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 257,
    },
    U32Dist::BitsOffset {
        bits: 22,
        offset: 65793,
    },
]);

const APP_TYPE_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 1, offset: 2 },
    U32Dist::BitsOffset { bits: 2, offset: 4 },
]);

const HUFF_COUNT_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 3, offset: 2 },
    U32Dist::bits(8),
]);

const HUFF_VALUE_SPEC: U32Spec = U32Spec::new([
    U32Dist::bits(2),
    U32Dist::BitsOffset { bits: 2, offset: 4 },
    U32Dist::BitsOffset { bits: 4, offset: 8 },
    U32Dist::BitsOffset { bits: 8, offset: 1 },
]);

const LAST_NEEDED_PASS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::BitsOffset { bits: 3, offset: 3 },
]);

const COUNT_MORE_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::BitsOffset { bits: 2, offset: 1 },
    U32Dist::BitsOffset { bits: 4, offset: 4 },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 20,
    },
]);

const INDEX_DELTA_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::BitsOffset { bits: 3, offset: 1 },
    U32Dist::BitsOffset { bits: 5, offset: 9 },
    U32Dist::BitsOffset {
        bits: 28,
        offset: 41,
    },
]);

const EXTRA_ZERO_NUM_RUNS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 2, offset: 2 },
    U32Dist::BitsOffset { bits: 4, offset: 5 },
    U32Dist::BitsOffset {
        bits: 8,
        offset: 20,
    },
]);

// ---------------------------------------------------------------------------
// Parsed `jbrd` model (Tables 11–18)
// ---------------------------------------------------------------------------

/// Table 12 — `AppMarker` bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppMarker {
    /// `0` = raw (in Brotli payload), `1` = ICC, `2` = Exif, `3` = XMP.
    pub kind: u32,
    /// Total length including marker-length field (`1 + Bits(16)`).
    pub length: u32,
}

/// Table 13 — `QuantTable` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantTableRef {
    /// `0` = 8-bit, `1` = 16-bit.
    pub precision: u8,
    /// Table index `0..=3`.
    pub index: u8,
    /// Last table in its `DQT` segment.
    pub is_last: bool,
}

/// Table 14 — `HuffmanCode` bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuffmanCodeEntry {
    /// `false` = DC (`Tc = 0`), `true` = AC (`Tc = 1`).
    pub is_ac: bool,
    /// Table slot `0..=3` (`Th`).
    pub id: u8,
    /// Last table in its `DHT` segment.
    pub is_last: bool,
    /// 17 symbol counts indexed by bit length `0..=16` (`counts[0]` is 0;
    /// `counts[1..=16]` are the 16 DHT `L_i` bytes with the last non-zero
    /// entry incremented by 1 per Annex A.3).
    pub counts: [u8; 17],
    /// Symbol values (`sum(counts)` entries, including the trailing dummy
    /// symbol (`<= 256`) corresponding to the +1 count).
    pub values: Vec<u16>,
}

/// Table 16 — `ScanComponentInfo` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanComponentRef {
    pub comp_idx: u8,
    pub ac_tbl_idx: u8,
    pub dc_tbl_idx: u8,
}

/// Table 15 — `ScanInfo` bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanInfoEntry {
    pub ss: u8,
    pub se: u8,
    pub al: u8,
    pub ah: u8,
    pub components: Vec<ScanComponentRef>,
    pub last_needed_pass: u32,
}

/// Table 18 — `ExtraZeroRun` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraZeroRun {
    pub num_runs: u32,
    /// Block index in the scan (delta-decoded from `run_length`).
    pub block_idx: u32,
}

/// Table 17 — `ScanMoreInfo` bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanMoreInfoEntry {
    pub reset_points: Vec<u32>,
    pub extra_zero_runs: Vec<ExtraZeroRun>,
}

/// Parsed `jbrd` box (ISO/IEC 18181-2 §9.11 Table 11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpegBitstreamData {
    pub is_grey: bool,
    pub markers: Vec<u8>,
    pub app_markers: Vec<AppMarker>,
    pub com_lengths: Vec<u32>,
    pub quant_tables: Vec<QuantTableRef>,
    pub comp_type: u8,
    pub component_ids: Vec<u8>,
    pub component_q_idx: Vec<u8>,
    pub huffman_codes: Vec<HuffmanCodeEntry>,
    pub scan_infos: Vec<ScanInfoEntry>,
    pub restart_interval: u16,
    pub scan_more_infos: Vec<ScanMoreInfoEntry>,
    pub intermarker_lengths: Vec<u32>,
    pub tail_data_length: u32,
    pub has_padding: bool,
    pub padding_bits: Vec<bool>,
    /// Raw payloads extracted from the trailing Brotli stream.
    pub app_data: Vec<Option<Vec<u8>>>,
    pub com_data: Vec<Vec<u8>>,
    pub intermarker_data: Vec<Vec<u8>>,
    pub tail_data: Vec<u8>,
}

fn jbrd_err(msg: impl Into<String>) -> DecodeError {
    DecodeError::Core(JpxlError::InvalidHeader(format!(
        "18181-2 9.11: {}",
        msg.into()
    )))
}

impl JpegBitstreamData {
    /// Parses a `jbrd` box payload (ISO/IEC 18181-2 §9.11 Tables 11–18).
    pub fn parse(payload: &[u8], guard: &mut AllocGuard) -> Result<Self> {
        let mut r = BitReader::new(payload);

        let is_grey = read_bool(&mut r)?;

        let mut markers = Vec::new();
        loop {
            if markers.len() >= 1 << 20 {
                return Err(jbrd_err("too many JPEG markers"));
            }
            let m = 0xC0u8 + (r.read_bits(6)? as u8);
            markers.push(m);
            if m == 0xD9 {
                break;
            }
        }

        let mut num_app_markers = 0usize;
        let mut num_com_markers = 0usize;
        let mut num_scans = 0usize;
        let mut num_intermarker = 0usize;
        let mut has_dri = false;
        for &m in &markers {
            match m {
                0xE0..=0xEF => num_app_markers += 1,
                0xFE => num_com_markers += 1,
                0xDA => num_scans += 1,
                0xFF => num_intermarker += 1,
                0xDD => has_dri = true,
                _ => {}
            }
        }

        let mut app_markers = Vec::with_capacity(num_app_markers);
        for _ in 0..num_app_markers {
            let kind = read_u32(&mut r, &APP_TYPE_SPEC)?;
            let length = 1 + r.read_bits(16)?;
            app_markers.push(AppMarker { kind, length });
        }

        let mut com_lengths = Vec::with_capacity(num_com_markers);
        for _ in 0..num_com_markers {
            com_lengths.push(1 + r.read_bits(16)?);
        }

        let num_quant_tables = (1 + r.read_bits(2)?) as usize;
        let mut quant_tables = Vec::with_capacity(num_quant_tables);
        for _ in 0..num_quant_tables {
            let precision = r.read_bits(1)? as u8;
            let index = r.read_bits(2)? as u8;
            let is_last = read_bool(&mut r)?;
            quant_tables.push(QuantTableRef {
                precision,
                index,
                is_last,
            });
        }

        let comp_type = r.read_bits(2)? as u8;
        let (num_comp, component_ids) = if comp_type == 3 {
            let n = (1 + r.read_bits(2)?) as usize;
            let mut ids = Vec::with_capacity(n);
            for _ in 0..n {
                ids.push(r.read_bits(8)? as u8);
            }
            (n, ids)
        } else {
            match comp_type {
                0 => (1, vec![1]),
                1 => (3, vec![1, 2, 3]),
                2 => (3, vec![b'R', b'G', b'B']),
                _ => return Err(jbrd_err("invalid comp_type")),
            }
        };

        let mut component_q_idx = Vec::with_capacity(num_comp);
        for _ in 0..num_comp {
            component_q_idx.push(r.read_bits(2)? as u8);
        }

        let num_huff = read_u32(&mut r, &NUM_HUFF_SPEC)? as usize;
        let mut huffman_codes = Vec::with_capacity(num_huff);
        for _ in 0..num_huff {
            let is_ac = read_bool(&mut r)?;
            let id = r.read_bits(2)? as u8;
            let is_last = read_bool(&mut r)?;
            let mut counts = [0u8; 17];
            let mut total = 0usize;
            for slot in &mut counts {
                let c = read_u32(&mut r, &HUFF_COUNT_SPEC)?;
                if c > 256 {
                    return Err(jbrd_err("Huffman count exceeds 256"));
                }
                *slot = u8::try_from(c).map_err(|_| jbrd_err("Huffman count overflow"))?;
                total += c as usize;
            }
            if total > 257 {
                return Err(jbrd_err("Huffman total symbols exceed 257"));
            }
            let mut values = Vec::with_capacity(total);
            for _ in 0..total {
                let v = read_u32(&mut r, &HUFF_VALUE_SPEC)?;
                if v > 256 {
                    return Err(jbrd_err(format!("Huffman value {v} > 256")));
                }
                values.push(v as u16);
            }
            huffman_codes.push(HuffmanCodeEntry {
                is_ac,
                id,
                is_last,
                counts,
                values,
            });
        }

        let mut scan_infos = Vec::with_capacity(num_scans);
        for _ in 0..num_scans {
            let n = (1 + r.read_bits(2)?) as usize;
            let ss = r.read_bits(6)? as u8;
            let se = r.read_bits(6)? as u8;
            let al = r.read_bits(4)? as u8;
            let ah = r.read_bits(4)? as u8;
            let mut components = Vec::with_capacity(n);
            for _ in 0..n {
                let comp_idx = r.read_bits(2)? as u8;
                let ac_tbl_idx = r.read_bits(2)? as u8;
                let dc_tbl_idx = r.read_bits(2)? as u8;
                components.push(ScanComponentRef {
                    comp_idx,
                    ac_tbl_idx,
                    dc_tbl_idx,
                });
            }
            let last_needed_pass = read_u32(&mut r, &LAST_NEEDED_PASS_SPEC)?;
            scan_infos.push(ScanInfoEntry {
                ss,
                se,
                al,
                ah,
                components,
                last_needed_pass,
            });
        }

        let restart_interval = if has_dri { r.read_bits(16)? as u16 } else { 0 };

        let mut scan_more_infos = Vec::with_capacity(num_scans);
        for _ in 0..num_scans {
            let num_reset_points = read_u32(&mut r, &COUNT_MORE_SPEC)? as usize;
            guard.charge((num_reset_points as u64).saturating_mul(4))?;
            let mut reset_points = Vec::with_capacity(num_reset_points);
            let mut acc = 0u32;
            for i in 0..num_reset_points {
                let delta = read_u32(&mut r, &INDEX_DELTA_SPEC)?;
                if i == 0 {
                    acc = delta;
                } else {
                    acc = acc
                        .checked_add(delta)
                        .and_then(|v| v.checked_add(1))
                        .ok_or_else(|| jbrd_err("reset_point overflow"))?;
                }
                reset_points.push(acc);
            }

            let num_ezr = read_u32(&mut r, &COUNT_MORE_SPEC)? as usize;
            guard.charge((num_ezr as u64).saturating_mul(8))?;
            let mut extra_zero_runs = Vec::with_capacity(num_ezr);
            let mut block_acc = 0u32;
            for i in 0..num_ezr {
                let num_runs = read_u32(&mut r, &EXTRA_ZERO_NUM_RUNS_SPEC)?;
                let delta = read_u32(&mut r, &INDEX_DELTA_SPEC)?;
                if i == 0 {
                    block_acc = delta;
                } else {
                    block_acc = block_acc
                        .checked_add(delta)
                        .and_then(|v| v.checked_add(1))
                        .ok_or_else(|| jbrd_err("extra_zero_run block_idx overflow"))?;
                }
                extra_zero_runs.push(ExtraZeroRun {
                    num_runs,
                    block_idx: block_acc,
                });
            }

            scan_more_infos.push(ScanMoreInfoEntry {
                reset_points,
                extra_zero_runs,
            });
        }

        let mut intermarker_lengths = Vec::with_capacity(num_intermarker);
        for _ in 0..num_intermarker {
            intermarker_lengths.push(r.read_bits(16)?);
        }

        let tail_data_length = read_u32(&mut r, &TAIL_DATA_LEN_SPEC)?;
        let has_padding = read_bool(&mut r)?;
        let padding_bits = if has_padding {
            let nbit = r.read_bits(24)? as usize;
            guard.charge(nbit as u64)?;
            let mut bits = Vec::with_capacity(nbit);
            for _ in 0..nbit {
                bits.push(read_bool(&mut r)?);
            }
            bits
        } else {
            Vec::new()
        };

        // Advance to next byte boundary before the trailing Brotli stream.
        r.zero_pad_to_byte()?;
        let brotli_offset = usize::try_from(r.total_bits_read() / 8)
            .map_err(|_| jbrd_err("oversized jbrd header"))?;
        let compressed = payload.get(brotli_offset..).unwrap_or_default();
        let raw = if compressed.is_empty() {
            Vec::new()
        } else {
            brotli_decompress_metered(compressed, "9.11", guard)?
        };

        let mut pos = 0usize;
        let mut take_bytes = |n: usize, label: &str| -> Result<Vec<u8>> {
            let end = pos
                .checked_add(n)
                .ok_or_else(|| jbrd_err(format!("{label} length overflow")))?;
            let slice = raw
                .get(pos..end)
                .ok_or_else(|| jbrd_err(format!("Brotli stream truncated in {label}")))?;
            pos = end;
            Ok(slice.to_vec())
        };

        let mut app_data = Vec::with_capacity(app_markers.len());
        for am in &app_markers {
            if am.kind == 0 {
                app_data.push(Some(take_bytes(am.length as usize, "APPn")?));
            } else {
                app_data.push(None);
            }
        }
        let mut com_data = Vec::with_capacity(com_lengths.len());
        for &len in &com_lengths {
            com_data.push(take_bytes(len as usize, "COM")?);
        }
        let mut intermarker_data = Vec::with_capacity(intermarker_lengths.len());
        for &len in &intermarker_lengths {
            intermarker_data.push(take_bytes(len as usize, "intermarker")?);
        }
        let tail_data = take_bytes(tail_data_length as usize, "tail_data")?;

        Ok(Self {
            is_grey,
            markers,
            app_markers,
            com_lengths,
            quant_tables,
            comp_type,
            component_ids,
            component_q_idx,
            huffman_codes,
            scan_infos,
            restart_interval,
            scan_more_infos,
            intermarker_lengths,
            tail_data_length,
            has_padding,
            padding_bits,
            app_data,
            com_data,
            intermarker_data,
            tail_data,
        })
    }
}

// ---------------------------------------------------------------------------
// Annex A — JPEG bitstream reconstruction
// ---------------------------------------------------------------------------

/// Reconstructs the byte-exact original JPEG bitstream from a Part 2 JPEG XL
/// container carrying a `jbrd` box (ISO/IEC 18181-2 §9.11 & Annex A).
///
/// # Errors
///
/// Returns an error if `data` is not a Part 2 container with a `jbrd` box, if
/// the codestream or `jbrd` box is malformed, or if resource limits are
/// exceeded.
pub fn reconstruct_jpeg(data: &[u8], limits: &Limits) -> Result<Vec<u8>> {
    let mut guard = AllocGuard::new(limits);
    if !is_container(data) {
        return Err(jbrd_err(
            "input is a naked codestream without a Part 2 container or jbrd box",
        ));
    }
    let tree = BoxTree::parse(data, &mut guard)?;
    let jbrd_payload = tree
        .jpeg_reconstruction()
        .ok_or_else(|| jbrd_err("container has no jbrd (JPEG bitstream reconstruction) box"))?;
    let jbrd = JpegBitstreamData::parse(jbrd_payload, &mut guard)?;
    let num_comp = jbrd.component_ids.len();
    if num_comp != 1 && num_comp != 3 {
        return Err(DecodeError::Unsupported {
            feature: "JPEG reconstruction with component count other than 1 or 3",
            clause: "ISO/IEC 18181-2 §9.11",
        });
    }
    let codestream = tree.codestream(&mut guard)?;
    let vardct = decode_vardct_for_jpeg(&codestream, limits, &mut guard)?;

    let exifs = tree.exif_all(&mut guard)?;
    let xmls = tree.xml_all(&mut guard)?;

    // Map JPEG component index -> JXL channel index ([0=X/Cb, 1=Y, 2=B/Cr]).
    // `num_comp` is verified to be 1 or 3 above.
    let jxl_channel_for = |comp: usize| -> usize {
        if jbrd.is_grey {
            1
        } else if vardct.header.do_ycbcr {
            match comp {
                0 => 1, // Y
                1 => 0, // Cb -> X
                2 => 2, // Cr -> B
                _ => unreachable!("num_comp is 1 or 3"),
            }
        } else {
            comp
        }
    };

    // Recover 8x8 quantization tables per JPEG q_idx from the RAW DCT8 dequant
    // matrix and LF dequantization multipliers (Part 1 I.2.4 / Part 2 A.7).
    let dqt_by_slot = recover_quant_tables(&jbrd, &vardct, jxl_channel_for)?;
    let (hshift, vshift) = crate::vardct::lf::jpeg_upsampling_shifts(vardct.header.jpeg_upsampling);
    let subsampled = hshift != [0; 3] || vshift != [0; 3];
    let lf_cfl = crate::vardct::cfl::CflFactors::for_lf(&vardct.lf_chan_corr).at(0, 0);

    // Sampling factors per JPEG component from frame_header.jpeg_upsampling.
    let samp_factors = sampling_factors_for(&jbrd, &vardct, jxl_channel_for);

    // Build jpxl_jpeg ComponentPlanes from decoded JXL VarDCT blocks.
    let width = u16::try_from(vardct.headers.width())
        .map_err(|_| jbrd_err("image width exceeds JPEG 16-bit limit"))?;
    let height = u16::try_from(vardct.headers.height())
        .map_err(|_| jbrd_err("image height exceeds JPEG 16-bit limit"))?;

    // Per-JXL-channel natural-order 8x8 DQT values for I.6 CfL rescaling.
    let mut nat_q_by_jch = [[1i64; 64]; 3];
    for comp in 0..num_comp {
        let jch = jxl_channel_for(comp);
        if let Some(zz) = dqt_by_slot
            .get(jbrd.component_q_idx[comp] as usize)
            .and_then(|o| *o)
        {
            for k in 0..64 {
                nat_q_by_jch[jch][ZIGZAG_TO_NATURAL[k] as usize] = i64::from(zz[k]).max(1);
            }
        }
    }
    let colour_factor = i64::from(vardct.lf_chan_corr.colour_factor).max(1);

    let mut jpeg_planes = Vec::with_capacity(num_comp);
    let mut sof_components = Vec::with_capacity(num_comp);
    for (comp, &(h, v)) in samp_factors.iter().enumerate().take(num_comp) {
        let jch = jxl_channel_for(comp);
        let (bw, bh) = vardct.channel_dims[jch];
        let src_blocks = &vardct.blocks[jch];
        let y_blocks = &vardct.blocks[1];
        let apply_cfl = !subsampled && !jbrd.is_grey && (jch == 0 || jch == 2);
        let mut dst_blocks = Vec::with_capacity(src_blocks.len());
        for (bi, blk) in src_blocks.iter().enumerate() {
            let bx = bi % bw;
            let by = bi / bw;
            let tile_idx = (by / 8) * vardct.cfl_tiles_w + (bx / 8);
            let (k_x_hf, k_b_hf) = vardct
                .hf_cfl_tiles
                .get(tile_idx)
                .copied()
                .unwrap_or((0.0, 0.0));
            let k_hf = if jch == 0 { k_x_hf } else { k_b_hf };
            let k_lf = if jch == 0 { lf_cfl.0 } else { lf_cfl.1 };
            let y_blk = y_blocks.get(bi);

            // 11-bit fixed-point CfL slope matching Part 2 JPEG reconstruction:
            //   k_2048 = trunc((base_corr + factor / colour_factor) * 2048)
            //   m      = (k_2048 * ((qy << 11) / qc) + 1024) >> 11
            //   pred   = (y * m + 1024) >> 11
            let k_hf_2048 = if k_hf == 0.0 {
                0i64
            } else {
                let base = if jch == 0 {
                    f64::from(vardct.lf_chan_corr.base_correlation_x)
                } else {
                    f64::from(vardct.lf_chan_corr.base_correlation_b)
                };
                let factor = ((f64::from(k_hf) - base) * colour_factor as f64).round() as i64;
                ((base * 2048.0).trunc() as i64) + (factor * 2048) / colour_factor
            };
            let k_lf_2048 = if k_lf == 0.0 {
                0i64
            } else {
                (f64::from(k_lf) * 2048.0).trunc() as i64
            };

            let dc_bias = if !vardct.header.do_ycbcr {
                (1024 / nat_q_by_jch[jch][0]) as i32
            } else {
                0
            };

            let mut coeff = [0i16; 64];
            for r in 0..8 {
                for c in 0..8 {
                    let mut val = blk[c * 8 + r];
                    if apply_cfl && let Some(yb) = y_blk {
                        let yv = i64::from(yb[c * 8 + r]);
                        let k_2048 = if r == 0 && c == 0 {
                            k_lf_2048
                        } else {
                            k_hf_2048
                        };
                        if yv != 0 && k_2048 != 0 {
                            let nat = r * 8 + c;
                            let q_ratio_2048 =
                                (nat_q_by_jch[1][nat] << 11) / nat_q_by_jch[jch][nat];
                            let m = (k_2048 * q_ratio_2048 + 1024) >> 11;
                            let pred = ((yv * m + 1024) >> 11) as i32;
                            val += pred;
                        }
                    }
                    if r == 0 && c == 0 {
                        val -= dc_bias;
                    }
                    coeff[r * 8 + c] = i16::try_from(val)
                        .map_err(|_| jbrd_err("DCT coefficient outside i16 range"))?;
                }
            }
            dst_blocks.push(coeff);
        }
        jpeg_planes.push(jpxl_jpeg::ComponentPlane {
            id: ComponentId(jbrd.component_ids[comp]),
            h,
            v,
            blocks_per_line: bw,
            block_rows: bh,
            blocks: dst_blocks,
        });
        sof_components.push(FrameComponent {
            id: ComponentId(jbrd.component_ids[comp]),
            h,
            v,
            quant_id: jbrd.component_q_idx[comp],
        });
    }

    // Reconstruct the JPEG bitstream in Annex A marker order.
    let mut out = Vec::new();
    out.extend_from_slice(&[0xFF, 0xD8]); // SOI (A.1)

    let mut app_idx = 0usize;
    let mut com_idx = 0usize;
    let mut quant_idx = 0usize;
    let mut huff_idx = 0usize;
    let mut scan_idx = 0usize;
    let mut inter_idx = 0usize;
    let mut exif_idx = 0usize;
    let mut xml_idx = 0usize;
    let mut icc_offset = 0usize;
    let icc_total_parts = jbrd.app_markers.iter().filter(|a| a.kind == 1).count();
    let mut icc_part_num = 0usize;
    let mut pad_cursor = 0usize;
    let mut last_dqt_values = [1u16; 64];
    let mut dc_tables: [Option<HuffmanTable>; 4] = Default::default();
    let mut ac_tables: [Option<HuffmanTable>; 4] = Default::default();
    let mut active_frame: Option<JpegFrameHeader> = None;

    for &marker in &jbrd.markers {
        match marker {
            // A.2 SOF
            0xC0 | 0xC1 | 0xC2 | 0xC9 | 0xCA => {
                let kind = match marker {
                    0xC0 => SofKind::BaselineSequential,
                    0xC1 => SofKind::ExtendedSequential,
                    0xC2 => SofKind::Progressive,
                    _ => {
                        return Err(jbrd_err(format!("unsupported SOF marker 0x{marker:02X}")));
                    }
                };
                let fh = JpegFrameHeader {
                    kind,
                    code: marker,
                    precision: 8,
                    height,
                    width,
                    components: sof_components.clone(),
                };
                let len = u16::try_from(8 + 3 * num_comp)
                    .map_err(|_| jbrd_err("SOF segment too long"))?;
                out.extend_from_slice(&[0xFF, marker]);
                out.extend_from_slice(&len.to_be_bytes());
                out.push(8);
                out.extend_from_slice(&height.to_be_bytes());
                out.extend_from_slice(&width.to_be_bytes());
                out.push(num_comp as u8);
                for c in &fh.components {
                    out.push(c.id.0);
                    out.push((c.h << 4) | c.v);
                    out.push(c.quant_id);
                }
                active_frame = Some(fh);
            }
            // A.3 DHT
            0xC4 => {
                let mut body = Vec::new();
                loop {
                    let hc = jbrd
                        .huffman_codes
                        .get(huff_idx)
                        .ok_or_else(|| jbrd_err("DHT marker ran out of huffman_codes"))?;
                    huff_idx += 1;

                    let class = if hc.is_ac { 1u8 } else { 0u8 };
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&hc.counts[1..17]);
                    // Annex A.3: decrement the last non-zero count by 1 (removing
                    // the implicit dummy symbol `256` used to complete the tree).
                    let mut last_nz = None;
                    for (i, &c) in counts.iter().enumerate() {
                        if c > 0 {
                            last_nz = Some(i);
                        }
                    }
                    let mut values_u8 = Vec::with_capacity(hc.values.len());
                    if let Some(idx) = last_nz {
                        counts[idx] = counts[idx].saturating_sub(1);
                    }
                    let new_total: usize = counts.iter().map(|&c| c as usize).sum();
                    for &v in hc.values.iter().take(new_total) {
                        values_u8
                            .push(u8::try_from(v).map_err(|_| jbrd_err("DHT symbol value > 255"))?);
                    }

                    body.push((class << 4) | hc.id);
                    body.extend_from_slice(&counts);
                    body.extend_from_slice(&values_u8);

                    let table = HuffmanTable::new(class, hc.id, counts, values_u8)
                        .map_err(|e| jbrd_err(format!("invalid DHT table: {e}")))?;
                    let slot = if class == 0 {
                        &mut dc_tables
                    } else {
                        &mut ac_tables
                    };
                    if let Some(dst) = slot.get_mut(hc.id as usize) {
                        *dst = Some(table);
                    }

                    if hc.is_last {
                        break;
                    }
                }
                let len = u16::try_from(body.len() + 2)
                    .map_err(|_| jbrd_err("DHT segment exceeds 65535 bytes"))?;
                out.extend_from_slice(&[0xFF, 0xC4]);
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(&body);
            }
            // A.4 RSTn
            0xD0..=0xD7 => {
                out.extend_from_slice(&[0xFF, marker]);
            }
            // A.5 EOI
            0xD9 => {
                out.extend_from_slice(&[0xFF, 0xD9]);
                out.extend_from_slice(&jbrd.tail_data);
            }
            // A.6 SOS
            0xDA => {
                let frame = active_frame
                    .as_ref()
                    .ok_or_else(|| jbrd_err("SOS before SOF"))?;
                let si = jbrd
                    .scan_infos
                    .get(scan_idx)
                    .ok_or_else(|| jbrd_err("SOS ran out of scan_infos"))?;
                let smi = jbrd
                    .scan_more_infos
                    .get(scan_idx)
                    .ok_or_else(|| jbrd_err("SOS ran out of scan_more_infos"))?;
                scan_idx += 1;

                let mut scan_comps = Vec::with_capacity(si.components.len());
                for c in &si.components {
                    let id = *jbrd
                        .component_ids
                        .get(c.comp_idx as usize)
                        .ok_or_else(|| jbrd_err("scan component index out of range"))?;
                    scan_comps.push(ScanComponent {
                        id: ComponentId(id),
                        dc_table: c.dc_tbl_idx,
                        ac_table: c.ac_tbl_idx,
                    });
                }
                let scan_hdr = ScanHeader {
                    components: scan_comps,
                    spectral_start: si.ss,
                    spectral_end: si.se,
                    approx_high: si.ah,
                    approx_low: si.al,
                };
                let len = u16::try_from(6 + 2 * scan_hdr.components.len())
                    .map_err(|_| jbrd_err("SOS too long"))?;
                out.extend_from_slice(&[0xFF, 0xDA]);
                out.extend_from_slice(&len.to_be_bytes());
                out.push(scan_hdr.components.len() as u8);
                for c in &scan_hdr.components {
                    out.push(c.id.0);
                    out.push((c.dc_table << 4) | c.ac_table);
                }
                out.push(scan_hdr.spectral_start);
                out.push(scan_hdr.spectral_end);
                out.push((scan_hdr.approx_high << 4) | scan_hdr.approx_low);

                encode_annex_a_scan(
                    &mut out,
                    frame,
                    &jpeg_planes,
                    &scan_hdr,
                    &dc_tables,
                    &ac_tables,
                    jbrd.restart_interval,
                    smi,
                    jbrd.has_padding,
                    &jbrd.padding_bits,
                    &mut pad_cursor,
                )?;
            }
            // A.7 DQT
            0xDB => {
                let mut body = Vec::new();
                loop {
                    let q = jbrd
                        .quant_tables
                        .get(quant_idx)
                        .ok_or_else(|| jbrd_err("DQT marker ran out of quant_tables"))?;
                    quant_idx += 1;
                    let vals = dqt_by_slot
                        .get(q.index as usize)
                        .and_then(|o| *o)
                        .unwrap_or(last_dqt_values);
                    last_dqt_values = vals;

                    body.push((q.precision << 4) | q.index);
                    if q.precision == 0 {
                        for &v in &vals {
                            body.push(v.to_be_bytes()[1]);
                        }
                    } else {
                        for &v in &vals {
                            body.extend_from_slice(&v.to_be_bytes());
                        }
                    }
                    if q.is_last {
                        break;
                    }
                }
                let len = u16::try_from(body.len() + 2)
                    .map_err(|_| jbrd_err("DQT segment exceeds 65535 bytes"))?;
                out.extend_from_slice(&[0xFF, 0xDB]);
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(&body);
            }
            // A.8 DRI
            0xDD => {
                out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
                out.extend_from_slice(&jbrd.restart_interval.to_be_bytes());
            }
            // A.9 APPn
            0xE0..=0xEF => {
                let am = jbrd
                    .app_markers
                    .get(app_idx)
                    .ok_or_else(|| jbrd_err("APPn marker ran out of app_markers"))?;
                let raw_opt = jbrd.app_data.get(app_idx).and_then(|o| o.as_ref());
                app_idx += 1;

                match am.kind {
                    0 => {
                        let bytes =
                            raw_opt.ok_or_else(|| jbrd_err("missing APPn type-0 payload"))?;
                        out.push(0xFF);
                        out.extend_from_slice(bytes);
                    }
                    1 => {
                        let icc = vardct
                            .icc_profile
                            .as_ref()
                            .ok_or_else(|| jbrd_err("APPn type 1 requires codestream ICC"))?;
                        icc_part_num += 1;
                        let seg_len = u16::try_from(am.length.saturating_sub(1))
                            .map_err(|_| jbrd_err("ICC APP2 segment length overflow"))?;
                        let frag_len = (am.length as usize)
                            .checked_sub(17)
                            .ok_or_else(|| jbrd_err("ICC APP2 length < 17"))?;
                        let frag = icc
                            .get(icc_offset..icc_offset + frag_len)
                            .ok_or_else(|| jbrd_err("ICC profile shorter than APP2 fragments"))?;
                        icc_offset += frag_len;

                        out.extend_from_slice(&[0xFF, 0xE2]);
                        out.extend_from_slice(&seg_len.to_be_bytes());
                        out.extend_from_slice(b"ICC_PROFILE\0");
                        out.push(icc_part_num as u8);
                        out.push(icc_total_parts as u8);
                        out.extend_from_slice(frag);
                    }
                    2 => {
                        let exif = exifs
                            .get(exif_idx)
                            .ok_or_else(|| jbrd_err("APPn type 2 missing Exif box"))?;
                        exif_idx += 1;
                        let seg_len = u16::try_from(am.length.saturating_sub(1))
                            .map_err(|_| jbrd_err("Exif APP1 length overflow"))?;
                        out.extend_from_slice(&[0xFF, 0xE1]);
                        out.extend_from_slice(&seg_len.to_be_bytes());
                        out.extend_from_slice(b"Exif\0\0");
                        out.extend_from_slice(&exif.payload);
                    }
                    3 => {
                        let xml = xmls
                            .get(xml_idx)
                            .ok_or_else(|| jbrd_err("APPn type 3 missing xml box"))?;
                        xml_idx += 1;
                        let seg_len = u16::try_from(am.length.saturating_sub(1))
                            .map_err(|_| jbrd_err("XMP APP1 length overflow"))?;
                        out.extend_from_slice(&[0xFF, 0xE1]);
                        out.extend_from_slice(&seg_len.to_be_bytes());
                        out.extend_from_slice(b"http://ns.adobe.com/xap/1.0/\0");
                        out.extend_from_slice(xml);
                    }
                    other => {
                        return Err(jbrd_err(format!("unknown APPn type {other}")));
                    }
                }
            }
            // A.10 COM (`com_data` carries `[0xFE, len_hi, len_lo, payload...]`,
            // matching `APPn` type-0 framing; verified against cjxl/djxl oracle).
            0xFE => {
                let bytes = jbrd
                    .com_data
                    .get(com_idx)
                    .ok_or_else(|| jbrd_err("COM marker ran out of com_data"))?;
                com_idx += 1;
                out.push(0xFF);
                out.extend_from_slice(bytes);
            }
            // A.11 Unrecognized intermarker
            0xFF => {
                let bytes = jbrd
                    .intermarker_data
                    .get(inter_idx)
                    .ok_or_else(|| jbrd_err("0xFF marker ran out of intermarker_data"))?;
                inter_idx += 1;
                out.extend_from_slice(bytes);
            }
            other => {
                return Err(jbrd_err(format!(
                    "unexpected marker 0x{other:02X} in jbrd marker stream"
                )));
            }
        }
    }

    Ok(out)
}

fn sampling_factors_for(
    jbrd: &JpegBitstreamData,
    vardct: &crate::decode::DecodedJpegVardct,
    jxl_channel_for: impl Fn(usize) -> usize,
) -> Vec<(u8, u8)> {
    let num_comp = jbrd.component_ids.len();
    let mut out = Vec::with_capacity(num_comp);
    for comp in 0..num_comp {
        if jbrd.is_grey {
            out.push((1, 1));
        } else {
            let jch = jxl_channel_for(comp);
            let code = vardct.header.jpeg_upsampling.get(jch).copied().unwrap_or(0);
            let (h, v) = match code {
                1 => (2, 2),
                2 => (2, 1),
                3 => (1, 2),
                _ => (1, 1),
            };
            out.push((h, v));
        }
    }
    out
}

fn recover_quant_tables(
    jbrd: &JpegBitstreamData,
    vardct: &crate::decode::DecodedJpegVardct,
    jxl_channel_for: impl Fn(usize) -> usize,
) -> Result<[Option<[u16; 64]>; 4]> {
    let mut slots: [Option<[u16; 64]>; 4] = [None; 4];
    let dct8_params = vardct
        .dequant_matrices
        .params(0)
        .map_err(|_| jbrd_err("missing DCT8 dequant matrix"))?;
    let raw_planes = dct8_params
        .raw_planes()
        .ok_or_else(|| jbrd_err("JPEG reconstruction requires RAW DCT8 dequant matrix"))?;
    let lf_muls = vardct.quantizer.lf_multipliers(&vardct.lf_dequant);
    let lf_arr = [lf_muls.x(), lf_muls.y(), lf_muls.b()];
    let scale_shift = (1u32 << vardct.extra_precision) as f64;
    let ac_mul = 65536.0
        / (f64::from(vardct.quantizer.global_scale) * f64::from(vardct.first_hf_mul.max(1)));
    let denom = f64::from(dct8_params.denominator());

    for (comp, &q_idx) in jbrd.component_q_idx.iter().enumerate() {
        let slot_idx = q_idx as usize;
        if slot_idx >= 4 || slots[slot_idx].is_some() {
            continue;
        }
        let jch = jxl_channel_for(comp);
        let raw = raw_planes
            .get(jch)
            .ok_or_else(|| jbrd_err("missing RAW dequant channel"))?;
        if raw.len() != 64 {
            return Err(jbrd_err("RAW DCT8 matrix is not 64 entries"));
        }
        let mut zigzag = [0u16; 64];
        // DC quantization step from LF dequant multiplier:
        // In JXL YCbCr, sample = (pixel - 128) / 255, and 8x8 DCT DC has
        // factor 1/8, so m_DC = Q[0] / (8 * 255) -> Q[0] = round(m_DC * 8 * 255).
        let q0 = ((f64::from(lf_arr[jch]) / scale_shift) * 8.0 * 255.0).round();
        zigzag[0] = (q0.clamp(1.0, 65535.0)) as u16;
        for k in 1..64 {
            let nat = ZIGZAG_TO_NATURAL[k] as usize;
            let r = nat / 8;
            let c = nat % 8;
            // Transposed indexing matching JXL DCT8 -> JPEG natural order.
            let m = f64::from(raw[c * 8 + r]) * denom * ac_mul;
            // For DCT8, JXL multiplies by 1/8 inside IDCT (or orthonormal 1/1),
            // check exact constant factor: m = Q[k] / (8 * 255) or 1 / (Q[k]...)!
            let qk = (m * 255.0 * 8.0).round();
            zigzag[k] = (qk.clamp(1.0, 65535.0)) as u16;
        }
        slots[slot_idx] = Some(zigzag);
    }
    Ok(slots)
}

// ---------------------------------------------------------------------------
// Annex A.6 scan encoder (supports reset_points, extra_zero_runs, bbit pool)
// ---------------------------------------------------------------------------

fn flush_annex_a_padding(
    writer: &mut EntropyWriter<'_>,
    has_padding: bool,
    padding_bits: &[bool],
    pad_cursor: &mut usize,
) -> Result<()> {
    let need = writer.bits_to_byte_boundary();
    if need == 0 {
        return Ok(());
    }
    let mut val = 0u32;
    for _ in 0..need {
        let bit = if has_padding {
            let b = *padding_bits
                .get(*pad_cursor)
                .ok_or_else(|| jbrd_err("ran out of jbrd padding bits"))?;
            *pad_cursor += 1;
            u32::from(b)
        } else {
            1u32
        };
        val = (val << 1) | bit;
    }
    writer.put_bits(val, need);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]
fn encode_annex_a_scan(
    out: &mut Vec<u8>,
    frame: &JpegFrameHeader,
    planes: &[jpxl_jpeg::ComponentPlane],
    header: &ScanHeader,
    dc_tables: &[Option<HuffmanTable>; 4],
    ac_tables: &[Option<HuffmanTable>; 4],
    restart_interval: u16,
    smi: &ScanMoreInfoEntry,
    has_padding: bool,
    padding_bits: &[bool],
    pad_cursor: &mut usize,
) -> Result<()> {
    let geom = frame
        .geometry()
        .map_err(|e| jbrd_err(format!("frame geometry: {e}")))?;
    let interleaved = header.is_interleaved();
    let ss = header.spectral_start as usize;
    let se = header.spectral_end as usize;
    let ah = header.approx_high;
    let al = header.approx_low;
    let ri = restart_interval as usize;

    let mut comp_info = Vec::with_capacity(header.components.len());
    for sc in &header.components {
        let fi = frame
            .components
            .iter()
            .position(|fc| fc.id == sc.id)
            .ok_or_else(|| jbrd_err("scan component id not in SOF"))?;
        let fc = &frame.components[fi];
        let dc = if ss == 0 {
            Some(
                dc_tables
                    .get(sc.dc_table as usize)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| jbrd_err("undefined DC Huffman table"))?,
            )
        } else {
            None
        };
        let ac = if se != 0 {
            Some(
                ac_tables
                    .get(sc.ac_table as usize)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| jbrd_err("undefined AC Huffman table"))?,
            )
        } else {
            None
        };
        comp_info.push((fi, fc.h as usize, fc.v as usize, dc, ac));
    }

    let (num_units, ni_bpl) = if interleaved {
        (geom.mcus_per_line * geom.mcu_rows, 0usize)
    } else {
        let fi = comp_info[0].0;
        let dims = frame
            .component_dims(fi, &geom)
            .map_err(|e| jbrd_err(format!("comp dims: {e}")))?;
        (
            dims.blocks_per_line_noninterleaved * dims.block_rows_noninterleaved,
            dims.blocks_per_line_noninterleaved,
        )
    };

    let mut writer = EntropyWriter::new(out);
    let mut dc_pred = vec![0i32; frame.components.len()];
    let mut restart_counter = 0u8;
    let mut ezr_idx = 0usize;
    let mut rp_idx = 0usize;
    let mut block_idx = 0u32;

    if !frame.kind.is_progressive() {
        for u in 0..num_units {
            if ri != 0 && u != 0 && u % ri == 0 {
                flush_annex_a_padding(&mut writer, has_padding, padding_bits, pad_cursor)?;
                writer
                    .write_aligned_bytes(&[0xFF, 0xD0 + (restart_counter & 7)])
                    .map_err(|e| jbrd_err(format!("RST write: {e}")))?;
                restart_counter = restart_counter.wrapping_add(1);
                dc_pred.fill(0);
            }
            let unit_blocks =
                collect_unit_blocks(interleaved, u, geom.mcus_per_line, ni_bpl, &comp_info);
            for (fi, bx, by, dc_opt, ac_opt) in unit_blocks {
                let dc_tbl = dc_opt.ok_or_else(|| jbrd_err("missing DC table"))?;
                let ac_tbl = ac_opt.ok_or_else(|| jbrd_err("missing AC table"))?;
                let blk = planes[fi]
                    .block(bx, by)
                    .ok_or_else(|| jbrd_err("block out of range"))?;

                // DC
                let diff = i32::from(blk[0]) - dc_pred[fi];
                dc_pred[fi] = i32::from(blk[0]);
                let s = magnitude_category(diff);
                dc_tbl
                    .encode(&mut writer, s as u8)
                    .map_err(|e| jbrd_err(format!("DC encode: {e}")))?;
                writer.put_bits(mantissa_bits(diff, s), s);

                // AC with extra_zero_run support
                let mut run = 0usize;
                for k in 1..=63usize {
                    let coeff = i32::from(blk[ZIGZAG_TO_NATURAL[k] as usize]);
                    if coeff == 0 {
                        run += 1;
                        continue;
                    }
                    while run >= 16 {
                        ac_tbl
                            .encode(&mut writer, 0xF0)
                            .map_err(|e| jbrd_err(format!("ZRL encode: {e}")))?;
                        run -= 16;
                    }
                    let s = magnitude_category(coeff);
                    ac_tbl
                        .encode(&mut writer, ((run as u8) << 4) | (s as u8))
                        .map_err(|e| jbrd_err(format!("AC encode: {e}")))?;
                    writer.put_bits(mantissa_bits(coeff, s), s);
                    run = 0;
                }
                if let Some(ezr) = smi.extra_zero_runs.get(ezr_idx)
                    && ezr.block_idx == block_idx
                {
                    ezr_idx += 1;
                    for _ in 0..ezr.num_runs {
                        ac_tbl
                            .encode(&mut writer, 0xF0)
                            .map_err(|e| jbrd_err(format!("extra ZRL: {e}")))?;
                        run = run.saturating_sub(16);
                    }
                }
                if run > 0 {
                    ac_tbl
                        .encode(&mut writer, 0x00)
                        .map_err(|e| jbrd_err(format!("EOB encode: {e}")))?;
                }
                block_idx += 1;
            }
        }
        flush_annex_a_padding(&mut writer, has_padding, padding_bits, pad_cursor)?;
        return Ok(());
    }

    // Progressive scans
    if ss == 0 {
        for u in 0..num_units {
            if ri != 0 && u != 0 && u % ri == 0 {
                flush_annex_a_padding(&mut writer, has_padding, padding_bits, pad_cursor)?;
                writer
                    .write_aligned_bytes(&[0xFF, 0xD0 + (restart_counter & 7)])
                    .map_err(|e| jbrd_err(format!("RST write: {e}")))?;
                restart_counter = restart_counter.wrapping_add(1);
                dc_pred.fill(0);
            }
            let unit_blocks =
                collect_unit_blocks(interleaved, u, geom.mcus_per_line, ni_bpl, &comp_info);
            for (fi, bx, by, dc_opt, _) in unit_blocks {
                let blk = planes[fi]
                    .block(bx, by)
                    .ok_or_else(|| jbrd_err("block out of range"))?;
                if ah == 0 {
                    let dc_tbl = dc_opt.ok_or_else(|| jbrd_err("missing DC table"))?;
                    let v = i32::from(blk[0]) >> al;
                    let diff = v - dc_pred[fi];
                    dc_pred[fi] = v;
                    let s = magnitude_category(diff);
                    dc_tbl
                        .encode(&mut writer, s as u8)
                        .map_err(|e| jbrd_err(format!("prog DC: {e}")))?;
                    writer.put_bits(mantissa_bits(diff, s), s);
                } else {
                    let bit = ((i32::from(blk[0]) >> al) & 1) as u32;
                    writer.put_bit(bit);
                }
            }
        }
    } else {
        // Progressive AC scan (non-interleaved)
        let (fi, _, _, _, ac_opt) = comp_info[0];
        let ac_tbl = ac_opt.ok_or_else(|| jbrd_err("missing AC table"))?;
        let mut eobrun = 0u32;
        let mut be: Vec<u8> = Vec::new();
        let emit_eob =
            |w: &mut EntropyWriter<'_>, eob: &mut u32, buf: &mut Vec<u8>| -> Result<()> {
                if *eob > 0 {
                    let e = *eob;
                    let n = 31 - e.leading_zeros();
                    ac_tbl
                        .encode(w, (n as u8) << 4)
                        .map_err(|err| jbrd_err(format!("EOBRUN: {err}")))?;
                    if n > 0 {
                        w.put_bits(e - (1 << n), n);
                    }
                    *eob = 0;
                }
                for &b in buf.iter() {
                    w.put_bit(u32::from(b));
                }
                buf.clear();
                Ok(())
            };

        for u in 0..num_units {
            if ri != 0 && u != 0 && u % ri == 0 {
                emit_eob(&mut writer, &mut eobrun, &mut be)?;
                flush_annex_a_padding(&mut writer, has_padding, padding_bits, pad_cursor)?;
                writer
                    .write_aligned_bytes(&[0xFF, 0xD0 + (restart_counter & 7)])
                    .map_err(|e| jbrd_err(format!("RST write: {e}")))?;
                restart_counter = restart_counter.wrapping_add(1);
            }
            if let Some(&rp) = smi.reset_points.get(rp_idx)
                && rp == block_idx
            {
                rp_idx += 1;
                emit_eob(&mut writer, &mut eobrun, &mut be)?;
            }
            let bx = u % ni_bpl;
            let by = u / ni_bpl;
            let blk = planes[fi]
                .block(bx, by)
                .ok_or_else(|| jbrd_err("block out of range"))?;

            let extra_zrls = if let Some(ezr) = smi.extra_zero_runs.get(ezr_idx) {
                if ezr.block_idx == block_idx {
                    ezr_idx += 1;
                    ezr.num_runs
                } else {
                    0
                }
            } else {
                0
            };

            if ah == 0 {
                let mut run = 0usize;
                for k in ss..=se {
                    let c = i32::from(blk[ZIGZAG_TO_NATURAL[k] as usize]);
                    let coef = if c >= 0 { c >> al } else { -((-c) >> al) };
                    if coef == 0 {
                        run += 1;
                        continue;
                    }
                    emit_eob(&mut writer, &mut eobrun, &mut be)?;
                    while run >= 16 {
                        ac_tbl
                            .encode(&mut writer, 0xF0)
                            .map_err(|e| jbrd_err(format!("prog ZRL: {e}")))?;
                        run -= 16;
                    }
                    let s = magnitude_category(coef);
                    ac_tbl
                        .encode(&mut writer, ((run as u8) << 4) | (s as u8))
                        .map_err(|e| jbrd_err(format!("prog AC: {e}")))?;
                    writer.put_bits(mantissa_bits(coef, s), s);
                    run = 0;
                }
                if extra_zrls > 0 {
                    emit_eob(&mut writer, &mut eobrun, &mut be)?;
                    for _ in 0..extra_zrls {
                        ac_tbl
                            .encode(&mut writer, 0xF0)
                            .map_err(|e| jbrd_err(format!("prog extra ZRL: {e}")))?;
                        run = run.saturating_sub(16);
                    }
                }
                if run > 0 {
                    eobrun += 1;
                    if eobrun == 0x7FFF {
                        emit_eob(&mut writer, &mut eobrun, &mut be)?;
                    }
                }
            } else {
                let mut run = 0usize;
                let mut br: Vec<(usize, u8)> = Vec::new();
                for k in ss..=se {
                    let c = i32::from(blk[ZIGZAG_TO_NATURAL[k] as usize]);
                    let mag = c.abs() >> al;
                    if mag == 0 {
                        run += 1;
                        continue;
                    }
                    if mag > 1 {
                        br.push((run, (mag & 1) as u8));
                        continue;
                    }
                    emit_eob(&mut writer, &mut eobrun, &mut be)?;
                    let num_zrl = run / 16;
                    let rem = run % 16;
                    let mut bi = 0usize;
                    for j in 0..num_zrl {
                        ac_tbl
                            .encode(&mut writer, 0xF0)
                            .map_err(|e| jbrd_err(format!("refine ZRL: {e}")))?;
                        while bi < br.len() && br[bi].0 / 16 == j {
                            writer.put_bit(u32::from(br[bi].1));
                            bi += 1;
                        }
                    }
                    ac_tbl
                        .encode(&mut writer, ((rem as u8) << 4) | 1)
                        .map_err(|e| jbrd_err(format!("refine AC: {e}")))?;
                    writer.put_bit(if c < 0 { 0 } else { 1 });
                    while bi < br.len() {
                        writer.put_bit(u32::from(br[bi].1));
                        bi += 1;
                    }
                    br.clear();
                    run = 0;
                }
                if extra_zrls > 0 {
                    emit_eob(&mut writer, &mut eobrun, &mut be)?;
                    let mut bi = 0usize;
                    for j in 0..(extra_zrls as usize) {
                        ac_tbl
                            .encode(&mut writer, 0xF0)
                            .map_err(|e| jbrd_err(format!("refine extra ZRL: {e}")))?;
                        while bi < br.len() && br[bi].0 / 16 == j {
                            writer.put_bit(u32::from(br[bi].1));
                            bi += 1;
                        }
                        run = run.saturating_sub(16);
                    }
                    br.drain(..bi);
                }
                if run > 0 || !br.is_empty() {
                    for &(_, bit) in &br {
                        be.push(bit);
                    }
                    eobrun += 1;
                    if eobrun == 0x7FFF {
                        emit_eob(&mut writer, &mut eobrun, &mut be)?;
                    }
                }
            }
            block_idx += 1;
        }
        emit_eob(&mut writer, &mut eobrun, &mut be)?;
    }

    flush_annex_a_padding(&mut writer, has_padding, padding_bits, pad_cursor)?;
    Ok(())
}

type UnitBlock<'a> = (
    usize,
    usize,
    usize,
    Option<&'a HuffmanTable>,
    Option<&'a HuffmanTable>,
);

#[allow(clippy::indexing_slicing)]
fn collect_unit_blocks<'a>(
    interleaved: bool,
    u: usize,
    mcus_per_line: usize,
    ni_bpl: usize,
    comp_info: &[UnitBlock<'a>],
) -> Vec<UnitBlock<'a>> {
    let mut out = Vec::new();
    if interleaved {
        let mx = u % mcus_per_line;
        let my = u / mcus_per_line;
        for &(fi, h, v, dc, ac) in comp_info {
            for vv in 0..v {
                for hh in 0..h {
                    out.push((fi, mx * h + hh, my * v + vv, dc, ac));
                }
            }
        }
    } else {
        let (fi, _, _, dc, ac) = comp_info[0];
        out.push((fi, u % ni_bpl, u / ni_bpl, dc, ac));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn corpus_case(case: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/conformance/testcases")
            .join(case)
    }

    #[test]
    fn reconstruct_official_conformance_jpegs_byte_exact() {
        for case in ["cafe", "bench_oriented_brg", "grayscale_jpeg"] {
            let dir = corpus_case(case);
            let input_path = dir.join("input.jxl");
            let ref_jpg_path = dir.join("reconstructed.jpg");
            if !input_path.exists() || !ref_jpg_path.exists() {
                continue;
            }
            let jxl = std::fs::read(&input_path).expect("read jxl");
            let expected = std::fs::read(&ref_jpg_path).expect("read reconstructed.jpg");
            let got = reconstruct_jpeg(&jxl, &Limits::default())
                .unwrap_or_else(|e| panic!("{case}: reconstruct_jpeg failed: {e}"));
            assert_eq!(
                got.len(),
                expected.len(),
                "{case}: reconstructed JPEG byte length mismatch"
            );
            assert_eq!(
                got, expected,
                "{case}: reconstructed JPEG must be byte-exact"
            );
            eprintln!("{case}: BYTE-EXACT MATCH ({} bytes)!", got.len());
        }
    }

    #[test]
    fn refuses_non_1_or_3_component_jbrd_with_unsupported() {
        use crate::testsupport::BitWriter;

        for num_comp in [2u32, 4u32] {
            // Minimal valid `jbrd` box with `comp_type = 3` and `num_comp`
            // components (e.g. 2 or 4 CMYK/YCCK components).
            let mut bw = BitWriter::new();
            bw.bool(false); // is_grey = false
            bw.u(6, 0xD9 - 0xC0); // single EOI marker -> 0 app/com/scans/intermarker/dri
            // num_quant_tables = 1 + u(2) -> 1 table
            bw.u(2, 0);
            bw.u(1, 0).u(2, 0).bool(true); // precision=0, index=0, is_last=true
            // comp_type = 3 (custom), num_comp = 1 + u(2)
            bw.u(2, 3);
            bw.u(2, num_comp - 1);
            for cid in 1..=num_comp {
                bw.u(8, cid);
            }
            // component_q_idx[num_comp]
            for _ in 0..num_comp {
                bw.u(2, 0);
            }
            // num_huff: U32 selector 1 => 2 + u(3), pick 2 (not used since 0 scans)
            // Wait: selector 0 => Val(4), or let's pick 0 huffman codes? NUM_HUFF_SPEC has min 2.
            // Pick selector 0 -> Val(4) with minimal empty tables (all counts 0).
            // Actually NUM_HUFF_SPEC selector 1, u(3)=0 -> 2 tables.
            bw.u(2, 1).u(3, 0);
            for _ in 0..2 {
                bw.bool(false).u(2, 0).bool(true);
                // 17 counts of 0 (HUFF_COUNT_SPEC selector 0 = Val(0))
                for _ in 0..17 {
                    bw.u(2, 0);
                }
            }
            // tail_data_length = 0 (selector 0)
            bw.u(2, 0);
            // has_padding = false
            bw.bool(false);
            let jbrd_payload = bw.finish_padded(0);

            // Wrap in minimal Part 2 container: Signature + ftyp + jbrd + empty jxlc.
            let mut container = Vec::new();
            container.extend_from_slice(&[
                0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
            ]);
            container.extend_from_slice(&[
                0x00, 0x00, 0x00, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0x00, 0x00,
                0x00, 0x00, b'j', b'x', b'l', b' ',
            ]);
            let jbrd_len = (jbrd_payload.len() + 8) as u32;
            container.extend_from_slice(&jbrd_len.to_be_bytes());
            container.extend_from_slice(b"jbrd");
            container.extend_from_slice(&jbrd_payload);
            // Minimal jxlc box (never reached because jbrd component check runs first).
            container.extend_from_slice(&10u32.to_be_bytes());
            container.extend_from_slice(b"jxlc");
            container.extend_from_slice(&[0xFF, 0x0A]);

            let err = reconstruct_jpeg(&container, &Limits::default())
                .expect_err("2- or 4-component jbrd must be refused");
            match err {
                DecodeError::Unsupported { feature, clause } => {
                    assert!(
                        clause.contains("9.11"),
                        "num_comp={num_comp}: expected ISO/IEC 18181-2 §9.11 citation, got {clause}"
                    );
                    assert!(
                        feature.contains("component count"),
                        "num_comp={num_comp}: unexpected message: {feature}"
                    );
                }
                other => {
                    panic!("num_comp={num_comp}: expected DecodeError::Unsupported, got {other:?}")
                }
            }
        }
    }
}
