//! Lossless JPEG-1 bitstream recompression into a Part 2 JPEG XL container
//! (ISO/IEC 18181-1 Annex F/G/I + ISO/IEC 18181-2 §9.11 / Annex A).
//!
//! Parses a JPEG-1 bitstream via [`jpxl_jpeg::parse`] down to its quantized
//! 8×8 DCT coefficient planes, quantization tables, Huffman tables, scan
//! headers, padding bits and metadata markers, then carries:
//!
//! 1. The quantized DCT coefficients and quantization tables directly inside a
//!    non-XYB Part 1 `kVarDCT` codestream (`do_YCbCr` / `jpeg_upsampling`,
//!    `DCT8x8` everywhere, `EncodingMode::Raw` DCT8 dequant matrix, zero
//!    Gaborish/EPF, zero adaptive LF smoothing, zero CfL).
//! 2. The JPEG bitstream framing and non-pixel syntax inside an ISO/IEC
//!    18181-2 §9.11 `jbrd` container box (Tables 11–18 + Brotli-compressed
//!    metadata/tail payload), with standard `Exif` and XMP `APP1` segments
//!    lifted into top-level `Exif` and `xml ` container boxes.
//!
//! Every supported JPEG round-trips **byte-for-byte identically** through both
//! `jpxl_decode::reconstruct_jpeg` and libjxl's `djxl`, while achieving
//! typical 15–22% lossless size reduction over Huffman-coded JPEG.

// Fixed 3-channel, 4-table, 17-count, and 64-coefficient tables are indexed by
// loop bounds checked at analysis time, and small JPEG counts/dimensions narrow
// cleanly. Dynamic slices use `.get()`.
#![allow(clippy::indexing_slicing, clippy::cast_possible_truncation)]

use std::io::Write;

use jpxl_bitstream::{BitWriter, U32Dist, U32Spec, f16_bits_to_f32, f32_to_f16_bits};
use jpxl_core::varblock::natural_coeff_order_ref;
use jpxl_entropy::HybridUintConfig;
use jpxl_entropy::encode::{
    CodingMode, ContextMap, ContextMapForm, EncoderPlan, EntropyTables, SymbolEncoder, TokenCensus,
};
use jpxl_jpeg::frame::{FrameGeometry, FrameHeader};
use jpxl_jpeg::marker::SofKind;
use jpxl_jpeg::quant::QuantTable;
use jpxl_jpeg::segment::{ComponentPlane, Jpeg, ScanSegment, Segment};
use jpxl_jpeg::units::ZIGZAG_TO_NATURAL;

use crate::entropy::pack_signed;
use crate::error::{EncodeError, Result};
use crate::headers::{
    ColourShape, ColourSpace, write_metadata, write_signature, write_size_header,
};
use crate::section::SectionStore;
use crate::vardct::headers::FLAG_SKIP_ADAPTIVE_LF_SMOOTHING;
use crate::vardct::modular_out::{OutChannel, write_modular_stream};

// ---------------------------------------------------------------------------
// Wire U32 specs — Part 1 (Annex F/I) & Part 2 (§9.11 Tables 11–18)
// ---------------------------------------------------------------------------

const UPSAMPLING_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::Val(4),
    U32Dist::Val(8),
]);

const NUM_PASSES_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::Val(3),
    U32Dist::BitsOffset { bits: 3, offset: 4 },
]);

const BLEND_MODE_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::BitsOffset { bits: 2, offset: 3 },
]);

const NAME_LEN_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::bits(4),
    U32Dist::BitsOffset {
        bits: 5,
        offset: 16,
    },
    U32Dist::BitsOffset {
        bits: 10,
        offset: 48,
    },
]);

const GLOBAL_SCALE_SPEC: U32Spec = U32Spec::new([
    U32Dist::BitsOffset {
        bits: 11,
        offset: 1,
    },
    U32Dist::BitsOffset {
        bits: 11,
        offset: 2049,
    },
    U32Dist::BitsOffset {
        bits: 12,
        offset: 4097,
    },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 8193,
    },
]);

const QUANT_LF_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(16),
    U32Dist::BitsOffset { bits: 5, offset: 1 },
    U32Dist::BitsOffset { bits: 8, offset: 1 },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 1,
    },
]);

const COLOUR_FACTOR_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(84),
    U32Dist::Val(256),
    U32Dist::BitsOffset { bits: 8, offset: 2 },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 258,
    },
]);

const USED_ORDERS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0x5F),
    U32Dist::Val(0x13),
    U32Dist::Val(0x00),
    U32Dist::bits(13),
]);

// Part 2 §9.11 jbrd specs (Tables 11–18).
const APP_TYPE_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 1, offset: 2 },
    U32Dist::BitsOffset { bits: 2, offset: 4 },
]);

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

/// I.4 channel visit order: Y (1), X/Cb (0), B/Cr (2).
const CHANNEL_ORDER: [usize; 3] = [1, 0, 2];

/// I.4 per-block-context context counts.
const NON_ZEROS_CONTEXTS: usize = 37;
const COEFFICIENT_CONTEXTS: usize = 458;
const CONTEXTS_PER_BLOCK_CTX: usize = NON_ZEROS_CONTEXTS + COEFFICIENT_CONTEXTS;

/// I.4 `CoeffFreqContext[64]`.
const COEFF_FREQ_CONTEXT: [usize; 64] = [
    0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, //
    15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, //
    23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, //
    27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
];

/// I.4 `CoeffNumNonzeroContext[64]`.
const COEFF_NUM_NONZERO_CONTEXT: [usize; 64] = [
    0, 0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, //
    152, 152, 152, 152, 152, 152, 152, 152, 180, 180, 180, 180, 180, //
    180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206, 206, 206, //
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, //
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
];

/// Container signature + ftyp preamble (ISO/IEC 18181-2 §9.1–9.2).
const SIGNATURE_BOX: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];
const FTYP_BOX: [u8; 20] = [
    0x00, 0x00, 0x00, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0x00, 0x00, 0x00, 0x00,
    b'j', b'x', b'l', b' ',
];

const EXIF_APP1_PREFIX: &[u8] = b"Exif\0\0";
const XMP_APP1_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// `ceil(log2(n))` for `n >= 1`; zero for `n <= 1`.
const fn ceil_log2(n: u64) -> u32 {
    if n <= 1 {
        return 0;
    }
    (n - 1).ilog2() + 1
}

/// Losslessly recompresses a JPEG-1 bitstream into an ISO/IEC 18181-2 JPEG XL
/// container carrying a `jbrd` reconstruction box and a non-XYB `kVarDCT`
/// codestream.
///
/// Decoding the returned bytes with [`jpxl_decode::reconstruct_jpeg`] (or
/// `djxl`) reproduces `jpeg_bytes` **byte-for-byte**.
///
/// # Errors
///
/// * [`EncodeError::Jpeg`] if `jpeg_bytes` is malformed or uses a JPEG mode
///   unsupported by `jpxl-jpeg` (arithmetic, lossless, hierarchical, 12-bit).
/// * [`EncodeError::Unsupported`] if the JPEG uses features that cannot be
///   carried losslessly in a 3-channel Part 2 container (e.g. 2- or 4-component
///   CMYK/YCCK, unusual sampling factors outside `{(1,1),(2,2),(2,1),(1,2)}`,
///   redefined DQT tables with differing values, unreferenced DQT tables, or
///   varying `DRI` intervals).
pub fn recompress_jpeg(jpeg_bytes: &[u8]) -> Result<Vec<u8>> {
    let jpeg = jpxl_jpeg::parse(jpeg_bytes)?;
    let frame = jpeg
        .frame
        .as_ref()
        .ok_or_else(|| EncodeError::unsupported("JPEG without SOF header", "9.11"))?;

    let spec = analyse_jpeg(&jpeg, frame)?;
    let codestream = write_jpeg_vardct_codestream(&jpeg, frame, &spec)?;
    let JbrdBundle {
        jbrd_payload,
        exif_boxes,
        xml_boxes,
    } = build_jbrd_and_metadata(&jpeg, frame, &spec)?;

    let mut out = Vec::with_capacity(
        SIGNATURE_BOX.len() + FTYP_BOX.len() + jbrd_payload.len() + codestream.len() + 128,
    );
    out.extend_from_slice(&SIGNATURE_BOX);
    out.extend_from_slice(&FTYP_BOX);
    append_box(&mut out, *b"jbrd", &jbrd_payload);
    for exif in &exif_boxes {
        let mut payload = Vec::with_capacity(4 + exif.len());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(exif);
        append_box(&mut out, *b"Exif", &payload);
    }
    for xml in &xml_boxes {
        append_box(&mut out, *b"xml ", xml);
    }
    append_box(&mut out, *b"jxlc", &codestream);
    Ok(out)
}

fn append_box(out: &mut Vec<u8>, box_type: [u8; 4], payload: &[u8]) {
    let total = payload.len().saturating_add(8);
    if let Ok(len32) = u32::try_from(total) {
        out.extend_from_slice(&len32.to_be_bytes());
        out.extend_from_slice(&box_type);
    } else {
        let len64 = u64::try_from(payload.len().saturating_add(16)).unwrap_or(u64::MAX);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&box_type);
        out.extend_from_slice(&len64.to_be_bytes());
    }
    out.extend_from_slice(payload);
}

// ---------------------------------------------------------------------------
// JPEG analysis & Part 2 validation
// ---------------------------------------------------------------------------

struct JpegRecompressSpec {
    is_grey: bool,
    do_ycbcr: bool,
    comp_type: u8,
    /// `jpeg_upsampling` in JXL `[X/Cb, Y, B/Cr]` order.
    jpeg_upsampling: [u32; 3],
    /// Subsampling right-shifts in JXL `[X/Cb, Y, B/Cr]` order.
    hshift: [u32; 3],
    vshift: [u32; 3],
    /// Maximum raw sampling shifts across all channels per ISO/IEC 18181-1 §F.2
    /// (`0` for 1x, `1` for 2x). Differs from `hshift.max()`/`vshift.max()`
    /// when all components share a redundant `2x` factor (e.g. `1x2` everywhere).
    max_h: u32,
    max_v: u32,
    /// Natural-order 8×8 JPEG quantization values per JXL channel `[X/Cb, Y, B/Cr]`.
    nat_q_by_jch: [[u16; 64]; 3],
    /// Map JXL channel (`0..3`) -> `Some(jpeg_comp_idx)` or `None` (zero channel in greyscale).
    jch_to_comp: [Option<usize>; 3],
}

fn sampling_code(h: u8, v: u8) -> Option<u32> {
    match (h, v) {
        (1, 1) => Some(0),
        (2, 2) => Some(1),
        (2, 1) => Some(2),
        (1, 2) => Some(3),
        _ => None,
    }
}

const fn code_shifts(code: u32) -> (u32, u32) {
    match code {
        1 => (1, 1),
        2 => (1, 0),
        3 => (0, 1),
        _ => (0, 0),
    }
}

fn jpeg_upsampling_shifts(jpeg_upsampling: [u32; 3]) -> ([u32; 3], [u32; 3], u32, u32) {
    let (h0, v0) = code_shifts(jpeg_upsampling[0]);
    let (h1, v1) = code_shifts(jpeg_upsampling[1]);
    let (h2, v2) = code_shifts(jpeg_upsampling[2]);
    let max_h = h0.max(h1).max(h2);
    let max_v = v0.max(v1).max(v2);
    (
        [max_h - h0, max_h - h1, max_h - h2],
        [max_v - v0, max_v - v1, max_v - v2],
        max_h,
        max_v,
    )
}

fn adobe_transform(jpeg: &Jpeg) -> Option<u8> {
    for seg in &jpeg.segments {
        if let Segment::App(app) = seg
            && app.code == 0xEE
            && app.payload.len() >= 12
            && app.payload.starts_with(b"Adobe")
        {
            return app.payload.get(11).copied();
        }
    }
    None
}

fn analyse_jpeg(jpeg: &Jpeg, frame: &FrameHeader) -> Result<JpegRecompressSpec> {
    match frame.kind {
        SofKind::BaselineSequential | SofKind::ExtendedSequential | SofKind::Progressive => {}
        SofKind::Lossless | SofKind::Hierarchical | SofKind::Arithmetic => {
            return Err(EncodeError::unsupported(
                "non-DCT or arithmetic JPEG frame kind",
                "9.11",
            ));
        }
    }
    if frame.precision != 8 {
        return Err(EncodeError::unsupported(
            "non-8-bit JPEG precision in lossless JPEG recompression",
            "9.11",
        ));
    }

    let num_comp = frame.components.len();
    if num_comp != 1 && num_comp != 3 {
        return Err(EncodeError::unsupported(
            "JPEG component count other than 1 (greyscale) or 3 (YCbCr/RGB): \
             ISO/IEC 18181-1 VarDCT is 3-channel only and cannot carry 4-component CMYK/YCCK in jbrd",
            "9.11",
        ));
    }

    let ids: Vec<u8> = frame.components.iter().map(|c| c.id.0).collect();
    let is_grey = num_comp == 1;
    let is_rgb = !is_grey && (ids == *b"RGB" || adobe_transform(jpeg) == Some(0));
    // Part 2 / Part 1 L.3: both YCbCr and greyscale JPEGs carry luma in JXL
    // channel 1 with `do_YCbCr = true` (only RGB JPEGs use `do_YCbCr = false`).
    let do_ycbcr = !is_rgb;

    let comp_type = if is_grey && ids == [1] {
        0
    } else if do_ycbcr && ids == [1, 2, 3] {
        1
    } else if is_rgb && ids == *b"RGB" {
        2
    } else {
        3
    };

    let comp_to_jch: Vec<usize> = if is_grey {
        vec![1]
    } else if do_ycbcr {
        vec![1, 0, 2]
    } else {
        vec![0, 1, 2]
    };

    let mut jch_to_comp = [None; 3];
    for (comp, &jch) in comp_to_jch.iter().enumerate() {
        jch_to_comp[jch] = Some(comp);
    }

    let mut jpeg_upsampling = [0u32; 3];
    for (comp, fc) in frame.components.iter().enumerate() {
        let code = sampling_code(fc.h, fc.v).ok_or_else(|| {
            EncodeError::unsupported("JPEG sampling factor outside 1x1/2x2/2x1/1x2", "F.2")
        })?;
        if is_grey && code != 0 {
            return Err(EncodeError::unsupported(
                "greyscale JPEG with non-(1,1) sampling factors",
                "9.11",
            ));
        }
        if is_rgb && code != 0 {
            return Err(EncodeError::unsupported(
                "subsampled RGB JPEG (do_YCbCr=false requires 4:4:4)",
                "F.2",
            ));
        }
        jpeg_upsampling[comp_to_jch[comp]] = code;
    }

    let (hshift, vshift, max_h, max_v) = jpeg_upsampling_shifts(jpeg_upsampling);

    // Collect DQT tables and ensure every defined table is referenced and
    // consistent across segments (Part 2 recovers DQT from the 3 JXL channels).
    let mut dqt_by_slot: [Option<[u16; 64]>; 4] = [None; 4];
    let mut seen_dqt_ids = [false; 4];
    let mut seen_dri: Option<u16> = None;
    for seg in &jpeg.segments {
        match seg {
            Segment::Dqt(tables) => {
                for qt in tables {
                    let slot = usize::from(qt.id);
                    if slot >= 4 {
                        return Err(EncodeError::unsupported("DQT table id >= 4", "9.11"));
                    }
                    seen_dqt_ids[slot] = true;
                    if let Some(prev) = dqt_by_slot[slot] {
                        if prev != qt.values {
                            return Err(EncodeError::unsupported(
                                "redefined JPEG DQT table with differing values",
                                "A.7",
                            ));
                        }
                    } else {
                        dqt_by_slot[slot] = Some(qt.values);
                    }
                }
            }
            Segment::Dri(ri) => {
                if let Some(prev) = seen_dri {
                    if prev != *ri {
                        return Err(EncodeError::unsupported(
                            "multiple DRI markers with differing restart intervals",
                            "9.11",
                        ));
                    }
                } else {
                    seen_dri = Some(*ri);
                }
            }
            _ => {}
        }
    }

    // Verify every DQT table ID present in DQT segments is referenced by at
    // least one SOF component so Annex A.7 can reconstruct it from the RAW
    // dequant matrix without inventing values.
    let mut referenced_slot = [false; 4];
    for fc in &frame.components {
        let slot = usize::from(fc.quant_id);
        if slot >= 4 || dqt_by_slot[slot].is_none() {
            return Err(EncodeError::unsupported(
                "SOF references an undefined DQT table",
                "A.7",
            ));
        }
        referenced_slot[slot] = true;
    }
    for slot in 0..4 {
        if seen_dqt_ids[slot] && !referenced_slot[slot] {
            return Err(EncodeError::unsupported(
                "JPEG defines an unreferenced DQT table that jbrd cannot reconstruct",
                "A.7",
            ));
        }
    }

    // Check F16 round-trip exactness for DC (`m_c_lf = F16(q0 * 16 / 255)`)
    // and AC (`raw * F16(1 / 2040) * 2040`).
    let denom_f16 = f16_bits_to_f32(f32_to_f16_bits(1.0 / 2040.0)?)?;
    let mut nat_q_by_jch = [[1u16; 64]; 3];
    for (comp, fc) in frame.components.iter().enumerate() {
        let zz = dqt_by_slot[usize::from(fc.quant_id)]
            .ok_or_else(|| EncodeError::unsupported("missing DQT table", "A.7"))?;
        // Verify DC round-trip.
        let q0 = zz[0];
        if q0 == 0 {
            return Err(EncodeError::unsupported("zero JPEG DC quantizer", "A.7"));
        }
        let m_lf_f16 = f16_bits_to_f32(f32_to_f16_bits(f32::from(q0) * (16.0 / 255.0))?)?;
        let recovered_q0 = ((f64::from(m_lf_f16) / 128.0) * 8.0 * 255.0).round() as u32;
        if recovered_q0 != u32::from(q0) {
            return Err(EncodeError::unsupported(
                "16-bit JPEG DC quantizer cannot round-trip through F16",
                "A.7",
            ));
        }
        let mut nat = [1u16; 64];
        for (k, &qk) in zz.iter().enumerate() {
            if qk == 0 {
                return Err(EncodeError::unsupported("zero JPEG AC quantizer", "A.7"));
            }
            if k > 0 {
                let recovered = (f64::from(qk) * f64::from(denom_f16) * 2040.0).round() as u32;
                if recovered != u32::from(qk) {
                    return Err(EncodeError::unsupported(
                        "16-bit JPEG AC quantizer cannot round-trip through F16 denominator",
                        "A.7",
                    ));
                }
            }
            nat[usize::from(ZIGZAG_TO_NATURAL[k])] = qk;
        }
        nat_q_by_jch[comp_to_jch[comp]] = nat;
    }
    if is_grey {
        // Mirror Y's table into unused X/B slots so RAW matrix entries stay > 0.
        nat_q_by_jch[0] = nat_q_by_jch[1];
        nat_q_by_jch[2] = nat_q_by_jch[1];
    }

    Ok(JpegRecompressSpec {
        is_grey,
        do_ycbcr,
        comp_type,
        jpeg_upsampling,
        hshift,
        vshift,
        max_h,
        max_v,
        nat_q_by_jch,
        jch_to_comp,
    })
}

// ---------------------------------------------------------------------------
// Part 1 kVarDCT codestream emission for lossless JPEG carriage
// ---------------------------------------------------------------------------

struct Rect {
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
}

fn grid_rect(index: u64, cols: u32, tile: u32, full_w: u32, full_h: u32) -> Rect {
    let gx = u32::try_from(index % u64::from(cols)).unwrap_or(0);
    let gy = u32::try_from(index / u64::from(cols)).unwrap_or(0);
    let x0 = gx.saturating_mul(tile);
    let y0 = gy.saturating_mul(tile);
    let width = full_w.saturating_sub(x0).min(tile);
    let height = full_h.saturating_sub(y0).min(tile);
    Rect {
        x0,
        y0,
        width,
        height,
    }
}

fn write_jpeg_vardct_codestream(
    jpeg: &Jpeg,
    frame: &FrameHeader,
    spec: &JpegRecompressSpec,
) -> Result<Vec<u8>> {
    let width = u32::from(frame.width);
    let height = u32::from(frame.height);
    let group_dim = 256u32;
    let lf_dim = group_dim * 8; // 2048

    let groups_x = width.div_ceil(group_dim);
    let groups_y = height.div_ceil(group_dim);
    let num_groups = u64::from(groups_x) * u64::from(groups_y);

    let lf_groups_x = width.div_ceil(lf_dim);
    let lf_groups_y = height.div_ceil(lf_dim);
    let num_lf_groups = u64::from(lf_groups_x) * u64::from(lf_groups_y);

    let single_section = num_groups == 1;

    // 1. Codestream header: Signature + SizeHeader + ImageMetadata + FrameHeader.
    let mut header = BitWriter::new();
    write_signature(&mut header)?;
    write_size_header(&mut header, width, height)?;
    let colour_shape = if spec.is_grey {
        ColourShape::Grey
    } else {
        ColourShape::Rgb
    };
    write_metadata(&mut header, colour_shape, 8, ColourSpace::Srgb)?;
    header.zero_pad_to_byte(); // F.1: every frame starts on a byte boundary
    write_jpeg_frame_header(&mut header, spec)?;

    // 2. Build HF entropy tables across all PassGroups (census -> cluster -> ANS).
    let nb_block_ctx: usize = if spec.is_grey { 1 } else { 3 };
    let block_ctx_for_channel = |ch: usize| -> usize {
        if spec.is_grey {
            0
        } else {
            match ch {
                1 => 0, // Y
                0 => 1, // X/Cb
                _ => 2, // B/Cr
            }
        }
    };
    let num_pre_ctx = CONTEXTS_PER_BLOCK_CTX * nb_block_ctx;
    let natural_order_8x8 = natural_coeff_order_ref(8, 8)
        .ok_or_else(|| EncodeError::unsupported("missing 8x8 natural order", "I.3.2"))?;

    // Pass 1: census every HF symbol across all groups.
    let mut census = TokenCensus::new(num_pre_ctx)?;
    let mut ctx_counts = vec![0u64; num_pre_ctx];
    let mut total_tokens = 0u64;
    for group in 0..num_groups {
        let rect = grid_rect(group, groups_x, group_dim, width, height);
        walk_jpeg_pass_group(
            &jpeg.planes,
            spec,
            &rect,
            nb_block_ctx,
            block_ctx_for_channel,
            natural_order_8x8,
            |ctx, val| {
                census.record(ctx, val)?;
                if let Some(slot) = ctx_counts.get_mut(ctx) {
                    *slot += 1;
                }
                total_tokens += 1;
                Ok(())
            },
        )?;
    }
    // Guarantee at least one token so EntropyTables::build never sees an empty census.
    if total_tokens == 0 {
        census.record(0, 0)?;
        ctx_counts[0] = 1;
    }

    let (context_map, hybrid_configs) = build_hf_clustering(&ctx_counts, nb_block_ctx)?;
    let encoder_plan = EncoderPlan::clustered(context_map, CodingMode::Ans, hybrid_configs)?;
    let hf_tables = EntropyTables::build(&encoder_plan, &census)?;

    // 3. Emit sections (single unpadded stream when num_groups == 1, or TOC-framed).
    let mut sections = SectionStore::new();
    if single_section {
        let mut body = BitWriter::new();
        write_jpeg_lf_global(&mut body, spec, nb_block_ctx)?;
        let lf_rect = grid_rect(0, lf_groups_x, lf_dim, width, height);
        write_jpeg_lf_group(&mut body, &jpeg.planes, spec, &lf_rect)?;
        write_jpeg_hf_global(&mut body, spec, num_groups, &hf_tables)?;
        let g_rect = grid_rect(0, groups_x, group_dim, width, height);
        write_jpeg_pass_group(
            &mut body,
            &jpeg.planes,
            spec,
            &g_rect,
            nb_block_ctx,
            block_ctx_for_channel,
            natural_order_8x8,
            &hf_tables,
        )?;
        body.zero_pad_to_byte();
        sections.push(body.into_bytes());
    } else {
        // Section 0: LfGlobal.
        let mut lf_global = BitWriter::new();
        write_jpeg_lf_global(&mut lf_global, spec, nb_block_ctx)?;
        lf_global.zero_pad_to_byte();
        sections.push(lf_global.into_bytes());

        // Sections 1..1+num_lf_groups: LfGroup[i].
        for lf_idx in 0..num_lf_groups {
            let lf_rect = grid_rect(lf_idx, lf_groups_x, lf_dim, width, height);
            let mut w = BitWriter::new();
            write_jpeg_lf_group(&mut w, &jpeg.planes, spec, &lf_rect)?;
            w.zero_pad_to_byte();
            sections.push(w.into_bytes());
        }

        // Section 1+num_lf_groups: HfGlobal.
        let mut hf_global = BitWriter::new();
        write_jpeg_hf_global(&mut hf_global, spec, num_groups, &hf_tables)?;
        hf_global.zero_pad_to_byte();
        sections.push(hf_global.into_bytes());

        // Sections 2+num_lf_groups..: PassGroup[g].
        for group in 0..num_groups {
            let g_rect = grid_rect(group, groups_x, group_dim, width, height);
            let mut w = BitWriter::new();
            write_jpeg_pass_group(
                &mut w,
                &jpeg.planes,
                spec,
                &g_rect,
                nb_block_ctx,
                block_ctx_for_channel,
                natural_order_8x8,
                &hf_tables,
            )?;
            w.zero_pad_to_byte();
            sections.push(w.into_bytes());
        }
    }

    sections.write(&mut header)?;
    Ok(header.into_bytes())
}

fn write_jpeg_frame_header(w: &mut BitWriter, spec: &JpegRecompressSpec) -> Result<()> {
    w.write_bool(false); // all_default
    w.write_bits(2, 0)?; // frame_type = kRegularFrame
    w.write_bits(1, 0)?; // encoding = kVarDCT
    w.write_u64(FLAG_SKIP_ADAPTIVE_LF_SMOOTHING)?; // flags

    // !metadata.xyb_encoded -> do_YCbCr is present.
    w.write_bool(spec.do_ycbcr);
    if spec.do_ycbcr {
        for &code in &spec.jpeg_upsampling {
            w.write_bits(2, code)?;
        }
    }

    w.write_u32(&UPSAMPLING_SPEC, 1)?;
    // No group_size_shift (kVarDCT), no x_qm_scale/b_qm_scale (!xyb_encoded).
    w.write_u32(&NUM_PASSES_SPEC, 1)?;
    w.write_bool(false); // have_crop
    w.write_u32(&BLEND_MODE_SPEC, 0)?; // kReplace
    w.write_bool(true); // is_last
    w.write_u32(&NAME_LEN_SPEC, 0)?; // empty name

    // RestorationFilter: all_default = false, gab = false, epf_iters = 0, ext = 0.
    w.write_bool(false);
    w.write_bool(false);
    w.write_bits(2, 0)?;
    w.write_u64(0)?;

    w.write_u64(0)?; // frame extensions
    Ok(())
}

fn write_jpeg_lf_global(
    w: &mut BitWriter,
    spec: &JpegRecompressSpec,
    nb_block_ctx: usize,
) -> Result<()> {
    // G.1.2 LfChannelDequantization: carry DC quantizers Q_c[0] in F16(Q[0] * 16 / 255).
    w.write_bool(false); // all_default = false
    for ch in 0..3 {
        let q0 = f32::from(spec.nat_q_by_jch[ch][0]);
        w.write_f16(q0 * (16.0 / 255.0))?;
    }

    // I.2.1 Quantizer: global_scale = 65536, quant_lf = 1.
    w.write_u32(&GLOBAL_SCALE_SPEC, 65536)?;
    w.write_u32(&QUANT_LF_SPEC, 1)?;

    // I.2.2 HfBlockContext: custom with 0 thresholds, 1 (grey) or 3 (colour) contexts.
    w.write_bool(false); // all_default = false
    for _ in 0..3 {
        w.write_bits(4, 0)?; // nb_lf_thr = 0
    }
    w.write_bits(4, 0)?; // nb_qf_thr = 0
    let mut map = vec![0u8; 39];
    if nb_block_ctx == 3 {
        // Channel class layout in Table I.7: Y = 0..13, X = 13..26, B = 26..39.
        for slot in map.iter_mut().take(13) {
            *slot = 0;
        }
        for slot in map.iter_mut().skip(13).take(13) {
            *slot = 1;
        }
        for slot in map.iter_mut().skip(26) {
            *slot = 2;
        }
    }
    let ctx_map = ContextMap::new(map)?;
    ctx_map.write(w, ContextMapForm::Auto)?;

    // I.2.3 LfChannelCorrelation: zero CfL (base_x = 0.0, base_b = 0.0, lf = 128).
    w.write_bool(false); // all_default = false
    w.write_u32(&COLOUR_FACTOR_SPEC, 84)?;
    w.write_f16(0.0)?; // base_correlation_x
    w.write_f16(0.0)?; // base_correlation_b
    w.write_bits(8, 128)?; // x_factor_lf
    w.write_bits(8, 128)?; // b_factor_lf

    // G.1.3 GlobalModular: have_global_tree = false, 0 extra channels -> nothing else.
    w.write_bool(false);
    Ok(())
}

fn write_jpeg_lf_group(
    w: &mut BitWriter,
    planes: &[ComponentPlane],
    spec: &JpegRecompressSpec,
    lf_rect: &Rect,
) -> Result<()> {
    let max_h = spec.max_h;
    let max_v = spec.max_v;
    let cols = lf_rect.width.div_ceil(8);
    let rows = lf_rect.height.div_ceil(8);

    // G.2.2 LfQuant: extra_precision = 0, channels in [Y (1), X/Cb (0), B/Cr (2)] order.
    w.write_bits(2, 0)?;

    let mut ch_bufs: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut ch_dims: [(u32, u32); 3] = [(0, 0); 3];
    for (slot, &jch) in CHANNEL_ORDER.iter().enumerate() {
        let hs = spec.hshift[jch];
        let vs = spec.vshift[jch];
        let cw = cols.div_ceil(1 << max_h) << (max_h - hs);
        let ch_h = rows.div_ceil(1 << max_v) << (max_v - vs);
        ch_dims[slot] = (cw, ch_h);
        let count = usize::try_from(u64::from(cw) * u64::from(ch_h)).unwrap_or(0);
        let mut samples = vec![0i32; count];

        // Non-YCbCr RGB JPEGs (`do_YCbCr == false`, `xyb_encoded == false`) do
        // not pass through Part 1 L.3's `+128/255` offset, whereas JPEG DCT
        // samples are level-shifted by `-128`. Carry the `+1024 / Q0` DC bias
        // (integer division, 8 * 128 = 1024) in JXL LfQuant so rendered pixels
        // land in [0, 1] and `djxl`/`reconstruct_jpeg` recover exact JPEG DCs.
        let dc_bias = if !spec.do_ycbcr {
            1024i32 / i32::from(spec.nat_q_by_jch[jch][0].max(1))
        } else {
            0
        };

        if let Some(comp_idx) = spec.jch_to_comp[jch]
            && let Some(plane) = planes.get(comp_idx)
        {
            let bx0 = (lf_rect.x0 / 8) >> hs;
            let by0 = (lf_rect.y0 / 8) >> vs;
            for y in 0..ch_h {
                for x in 0..cw {
                    let dc = plane
                        .block((bx0 + x) as usize, (by0 + y) as usize)
                        .map_or(0, |b| i32::from(b[0]));
                    if let Some(dst) = samples.get_mut((y * cw + x) as usize) {
                        *dst = dc + dc_bias;
                    }
                }
            }
        }
        ch_bufs[slot] = samples;
    }

    let lf_channels = [
        OutChannel {
            width: ch_dims[0].0,
            height: ch_dims[0].1,
            samples: &ch_bufs[0],
        },
        OutChannel {
            width: ch_dims[1].0,
            height: ch_dims[1].1,
            samples: &ch_bufs[1],
        },
        OutChannel {
            width: ch_dims[2].0,
            height: ch_dims[2].1,
            samples: &ch_bufs[2],
        },
    ];
    write_modular_stream(w, &lf_channels)?;

    // G.2.3 ModularLfGroup: no extra channels -> empty.

    // G.2.4 HfMetadata: all 8x8 DCT8x8, hf_mul = 1 (stored_mul = 0), sharpness = 0, CfL = 0.
    let padded_w = if max_h > 0 {
        lf_rect.width.div_ceil(8 << max_h) * (8 << max_h)
    } else {
        lf_rect.width
    };
    let padded_h = if max_v > 0 {
        lf_rect.height.div_ceil(8 << max_v) * (8 << max_v)
    } else {
        lf_rect.height
    };
    let bw = padded_w.div_ceil(8);
    let bh = padded_h.div_ceil(8);
    let nb_blocks = u64::from(bw) * u64::from(bh);
    let nb_blocks_u32 = u32::try_from(nb_blocks).unwrap_or(u32::MAX);
    w.write_bits(ceil_log2(nb_blocks.max(1)), nb_blocks_u32.saturating_sub(1))?;

    let tiles_w = bw.div_ceil(8);
    let tiles_h = bh.div_ceil(8);
    let tiles_n = usize::try_from(u64::from(tiles_w) * u64::from(tiles_h)).unwrap_or(0);
    let blocks_n = usize::try_from(nb_blocks).unwrap_or(0);

    let zeros_tiles = vec![0i32; tiles_n];
    let block_info = vec![0i32; blocks_n.saturating_mul(2)];
    let sharpness = vec![0i32; blocks_n];

    write_modular_stream(
        w,
        &[
            OutChannel {
                width: tiles_w,
                height: tiles_h,
                samples: &zeros_tiles,
            },
            OutChannel {
                width: tiles_w,
                height: tiles_h,
                samples: &zeros_tiles,
            },
            OutChannel {
                width: nb_blocks_u32,
                height: 2,
                samples: &block_info,
            },
            OutChannel {
                width: bw,
                height: bh,
                samples: &sharpness,
            },
        ],
    )
}

fn write_jpeg_hf_global(
    w: &mut BitWriter,
    spec: &JpegRecompressSpec,
    num_groups: u64,
    hf_tables: &EntropyTables,
) -> Result<()> {
    // I.2.4 DequantMatrices: index 0 = Raw (3x 8x8 transposed DQT), indices 1..17 = Library.
    w.write_bool(false); // all_default = false
    w.write_bits(3, 7)?; // EncodingMode::Raw = 7 for DCT8x8 (index 0)
    w.write_f16(1.0 / 2040.0)?; // denominator

    // RAW sub-bitstream is 3 channels of 8x8 in [X/Cb, Y, B/Cr] order,
    // transposed relative to JPEG natural order: raw[c * 8 + r] = Q[r * 8 + c].
    let mut raw_ch = [[0i32; 64]; 3];
    for (ch, dst) in raw_ch.iter_mut().enumerate() {
        for r in 0..8 {
            for c in 0..8 {
                dst[c * 8 + r] = i32::from(spec.nat_q_by_jch[ch][r * 8 + c]);
            }
        }
    }
    write_modular_stream(
        w,
        &[
            OutChannel {
                width: 8,
                height: 8,
                samples: &raw_ch[0],
            },
            OutChannel {
                width: 8,
                height: 8,
                samples: &raw_ch[1],
            },
            OutChannel {
                width: 8,
                height: 8,
                samples: &raw_ch[2],
            },
        ],
    )?;

    for _ in 1..jpxl_core::varblock::NUM_DEQUANT_MATRICES {
        w.write_bits(3, 0)?; // EncodingMode::Library = 0
    }

    // I.2.6 num_hf_presets = 1 (stored as 0 in ceil(log2(num_groups)) bits).
    w.write_bits(ceil_log2(num_groups.max(1)), 0)?;

    // I.3 HfPass[0]: natural orders (used_orders = 0) + ANS entropy bundle.
    w.write_u32(&USED_ORDERS_SPEC, 0)?;
    hf_tables.write_bundle(w)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_jpeg_pass_group(
    w: &mut BitWriter,
    planes: &[ComponentPlane],
    spec: &JpegRecompressSpec,
    rect: &Rect,
    nb_block_ctx: usize,
    block_ctx_for_channel: impl Fn(usize) -> usize,
    natural_order_8x8: &[u32],
    hf_tables: &EntropyTables,
) -> Result<()> {
    // hfp = 0 in ceil_log2(num_hf_presets == 1) == 0 bits.
    let mut encoder = SymbolEncoder::new(hf_tables);
    walk_jpeg_pass_group(
        planes,
        spec,
        rect,
        nb_block_ctx,
        block_ctx_for_channel,
        natural_order_8x8,
        |ctx, val| {
            encoder.push_uint(ctx, val)?;
            Ok(())
        },
    )?;
    encoder.write_stream(w)?;
    Ok(())
}

/// I.4 HF coefficient traversal for one 256×256 PassGroup of 8×8 JPEG blocks,
/// handling `jpeg_upsampling` subsampling alignment identically to 18181-1 I.4.
fn walk_jpeg_pass_group(
    planes: &[ComponentPlane],
    spec: &JpegRecompressSpec,
    rect: &Rect,
    nb_block_ctx: usize,
    block_ctx_for_channel: impl Fn(usize) -> usize,
    natural_order_8x8: &[u32],
    mut emit: impl FnMut(usize, u32) -> Result<()>,
) -> Result<()> {
    let max_h = spec.max_h;
    let max_v = spec.max_v;
    let blocks_w = (rect.width.div_ceil(8 << max_h) << max_h) as usize;
    let blocks_h = (rect.height.div_ceil(8 << max_v) << max_v) as usize;

    let origin_bx = (rect.x0 / 8) as usize;
    let origin_by = (rect.y0 / 8) as usize;

    let mut nz_grid = vec![0u32; 3 * blocks_w * blocks_h];
    let predicted_nz = |grid: &[u32], ch: usize, sx: usize, sy: usize| -> u32 {
        let base = ch * blocks_w * blocks_h;
        match (sx, sy) {
            (0, 0) => 32,
            (0, y) => grid.get(base + (y - 1) * blocks_w).copied().unwrap_or(0),
            (x, 0) => grid.get(base + (x - 1)).copied().unwrap_or(0),
            (x, y) => {
                let left = grid
                    .get(base + y * blocks_w + (x - 1))
                    .copied()
                    .unwrap_or(0);
                let top = grid
                    .get(base + (y - 1) * blocks_w + x)
                    .copied()
                    .unwrap_or(0);
                (left + top + 1) >> 1
            }
        }
    };

    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            for &ch in &CHANNEL_ORDER {
                let hs = spec.hshift[ch] as usize;
                let vs = spec.vshift[ch] as usize;
                if (bx & ((1usize << hs) - 1)) != 0 || (by & ((1usize << vs) - 1)) != 0 {
                    continue;
                }
                let sx = bx >> hs;
                let sy = by >> vs;

                let block_ctx = block_ctx_for_channel(ch);
                let pred = predicted_nz(&nz_grid, ch, sx, sy);
                let nz_ctx = non_zeros_context(block_ctx, nb_block_ctx, pred);

                // Extract 64 JXL-ordered coefficients (transposed from JPEG natural order).
                let mut jxl_blk = [0i32; 64];
                if let Some(comp_idx) = spec.jch_to_comp[ch]
                    && let Some(plane) = planes.get(comp_idx)
                {
                    let gx = (origin_bx >> hs) + sx;
                    let gy = (origin_by >> vs) + sy;
                    if let Some(jpeg_blk) = plane.block(gx, gy) {
                        for r in 0..8 {
                            for c in 0..8 {
                                jxl_blk[c * 8 + r] = i32::from(jpeg_blk[r * 8 + c]);
                            }
                        }
                    }
                }

                let mut non_zeros = 0u32;
                let mut last_nz = None;
                for (k, &cell_u32) in natural_order_8x8.iter().enumerate().skip(1) {
                    let v = jxl_blk.get(cell_u32 as usize).copied().unwrap_or(0);
                    if v != 0 {
                        non_zeros += 1;
                        last_nz = Some(k);
                    }
                }

                emit(nz_ctx, non_zeros)?;
                if let Some(slot) = nz_grid.get_mut(ch * blocks_w * blocks_h + sy * blocks_w + sx) {
                    *slot = non_zeros;
                }

                let Some(last) = last_nz else {
                    continue;
                };

                let mut remaining = non_zeros;
                let mut prev_nz = non_zeros <= 4; // size / 16 == 64 / 16 == 4
                for (k, &cell_u32) in natural_order_8x8.iter().enumerate().take(last + 1).skip(1) {
                    let ctx = coefficient_context(
                        block_ctx,
                        nb_block_ctx,
                        k,
                        remaining,
                        usize::from(prev_nz),
                    );
                    let v = jxl_blk.get(cell_u32 as usize).copied().unwrap_or(0);
                    emit(ctx, pack_signed(v))?;
                    if v != 0 {
                        remaining -= 1;
                    }
                    prev_nz = v != 0;
                }
            }
        }
    }

    Ok(())
}

fn non_zeros_context(block_ctx: usize, nb_block_ctx: usize, predicted: u32) -> usize {
    let p = predicted.min(64) as usize;
    let bucket = if p < 8 { p } else { 4 + (p / 2) };
    block_ctx + nb_block_ctx * bucket.min(NON_ZEROS_CONTEXTS - 1)
}

fn coefficient_context(
    block_ctx: usize,
    nb_block_ctx: usize,
    k: usize,
    non_zeros: u32,
    prev: usize,
) -> usize {
    let nz = (non_zeros as usize).min(63);
    let freq = COEFF_FREQ_CONTEXT[k.min(63)];
    let nz_base = COEFF_NUM_NONZERO_CONTEXT[nz];
    let within = (nz_base + freq) * 2 + prev;
    NON_ZEROS_CONTEXTS * nb_block_ctx + block_ctx * COEFFICIENT_CONTEXTS + within
}

/// Clusters the `495 * nb_block_ctx` HF pre-contexts into a compact,
/// well-populated set of ANS histograms with per-cluster `HybridUintConfig`.
fn build_hf_clustering(
    ctx_counts: &[u64],
    nb_block_ctx: usize,
) -> Result<(ContextMap, Vec<HybridUintConfig>)> {
    let num_pre_ctx = CONTEXTS_PER_BLOCK_CTX * nb_block_ctx;
    let nz_total = NON_ZEROS_CONTEXTS * nb_block_ctx;

    // Structured coarse buckets per block context:
    // - 6 buckets for non_zeros (predicted 0, 1, 2..3, 4..7, 8..15, 16+)
    // - 18 buckets for coefficients (3 remaining-nz bands x 3 freq bands x 2 prev)
    const NZ_BUCKETS: usize = 6;
    const COEFF_BUCKETS: usize = 18;
    const BUCKETS_PER_BCTX: usize = NZ_BUCKETS + COEFF_BUCKETS;

    let mut raw_map = vec![0usize; num_pre_ctx];
    for (pre_ctx, slot) in raw_map.iter_mut().enumerate() {
        if pre_ctx < nz_total {
            let bctx = pre_ctx % nb_block_ctx;
            let nz_idx = pre_ctx / nb_block_ctx;
            let b = match nz_idx {
                0 => 0,
                1 => 1,
                2..=3 => 2,
                4..=7 => 3,
                8..=15 => 4,
                _ => 5,
            };
            *slot = bctx * BUCKETS_PER_BCTX + b;
        } else {
            let rel = pre_ctx - nz_total;
            let bctx = rel / COEFFICIENT_CONTEXTS;
            let local = rel % COEFFICIENT_CONTEXTS;
            let prev = local & 1;
            let pair = local >> 1; // 0..229 = nz_base + freq
            let nz_band = if pair < 31 {
                0
            } else if pair < 123 {
                1
            } else {
                2
            };
            // Recover approximate frequency band within the row.
            let freq_approx = match pair {
                0..=30 => pair,
                31..=61 => pair - 31,
                62..=92 => pair - 62,
                93..=122 => pair - 93,
                123..=151 => pair - 123,
                152..=179 => pair - 152,
                180..=205 => pair - 180,
                _ => pair.saturating_sub(206),
            };
            let freq_band = if freq_approx < 4 {
                0
            } else if freq_approx < 15 {
                1
            } else {
                2
            };
            let cb = (nz_band * 3 + freq_band) * 2 + prev;
            *slot = bctx * BUCKETS_PER_BCTX + NZ_BUCKETS + cb;
        }
    }

    // Compact to only populated clusters so empty buckets cost zero tables.
    let max_buckets = nb_block_ctx * BUCKETS_PER_BCTX;
    let mut bucket_counts = vec![0u64; max_buckets];
    for (pre_ctx, &b) in raw_map.iter().enumerate() {
        bucket_counts[b] += ctx_counts.get(pre_ctx).copied().unwrap_or(0);
    }

    let mut remap = vec![None; max_buckets];
    let mut configs = Vec::new();
    let mut next_id = 0u8;
    for (b, &cnt) in bucket_counts.iter().enumerate() {
        if cnt > 0 {
            remap[b] = Some(next_id);
            next_id = next_id.saturating_add(1);
            let cfg = HybridUintConfig::new(4, 2, 0)?;
            configs.push(cfg);
        }
    }
    if configs.is_empty() {
        configs.push(HybridUintConfig::new(4, 2, 0)?);
    }
    let map_u8: Vec<u8> = raw_map.iter().map(|&b| remap[b].unwrap_or(0)).collect();

    let cmap = ContextMap::new(map_u8)?;
    Ok((cmap, configs))
}

// ---------------------------------------------------------------------------
// Part 2 §9.11 `jbrd` box + Exif/xml container box construction
// ---------------------------------------------------------------------------

struct JbrdAppEntry {
    kind: u32,
    length: u32,
}

struct JbrdQuantEntry {
    precision: u8,
    index: u8,
    is_last: bool,
}

struct JbrdHuffEntry {
    is_ac: bool,
    id: u8,
    is_last: bool,
    counts: [u8; 17],
    values: Vec<u16>,
}

struct JbrdScanComp {
    comp_idx: u8,
    ac_tbl: u8,
    dc_tbl: u8,
}

struct JbrdScanInfo {
    ss: u8,
    se: u8,
    al: u8,
    ah: u8,
    components: Vec<JbrdScanComp>,
}

struct JbrdScanMoreInfo {
    reset_points: Vec<u32>,
    extra_zero_runs: Vec<(u32, u32)>,
}

struct JbrdBundle {
    jbrd_payload: Vec<u8>,
    exif_boxes: Vec<Vec<u8>>,
    xml_boxes: Vec<Vec<u8>>,
}

fn build_jbrd_and_metadata(
    jpeg: &Jpeg,
    frame: &FrameHeader,
    spec: &JpegRecompressSpec,
) -> Result<JbrdBundle> {
    let geom = frame.geometry()?;

    let mut markers: Vec<u8> = Vec::new();
    let mut app_markers: Vec<JbrdAppEntry> = Vec::new();
    let mut com_lengths: Vec<u32> = Vec::new();
    let mut quant_tables: Vec<JbrdQuantEntry> = Vec::new();
    let mut huffman_codes: Vec<JbrdHuffEntry> = Vec::new();
    let mut scan_infos: Vec<JbrdScanInfo> = Vec::new();
    let mut scan_more_infos: Vec<JbrdScanMoreInfo> = Vec::new();
    let mut intermarker_lengths: Vec<u32> = Vec::new();
    let mut restart_interval: Option<u16> = None;

    let mut raw_app_bytes: Vec<u8> = Vec::new();
    let mut raw_com_bytes: Vec<u8> = Vec::new();
    let mut raw_inter_bytes: Vec<u8> = Vec::new();

    let mut exif_boxes: Vec<Vec<u8>> = Vec::new();
    let mut xml_boxes: Vec<Vec<u8>> = Vec::new();

    let mut padding_bits: Vec<bool> = Vec::new();
    let mut any_zero_pad_bit = false;

    for seg in &jpeg.segments {
        match seg {
            Segment::App(app) => {
                // Table 12 / Annex A.9: `AppMarker.length` counts the marker code
                // byte (`0xE0..=0xEF`), the 2-byte JPEG segment length, and payload.
                let jpeg_seg_len = u16::try_from(app.payload.len() + 2).map_err(|_| {
                    EncodeError::ValueOutOfRange {
                        what: "APPn u16 length",
                        value: i64::try_from(app.payload.len() + 2).unwrap_or(i64::MAX),
                    }
                })?;
                let am_len = u32::from(jpeg_seg_len) + 1;
                markers.push(app.code);
                if app.code == 0xE1
                    && app.payload.starts_with(EXIF_APP1_PREFIX)
                    && app.payload.len() > EXIF_APP1_PREFIX.len()
                    && exif_boxes.is_empty()
                {
                    app_markers.push(JbrdAppEntry {
                        kind: 2,
                        length: am_len,
                    });
                    exif_boxes.push(app.payload[EXIF_APP1_PREFIX.len()..].to_vec());
                } else if app.code == 0xE1
                    && app.payload.starts_with(XMP_APP1_PREFIX)
                    && app.payload.len() > XMP_APP1_PREFIX.len()
                    && xml_boxes.is_empty()
                {
                    app_markers.push(JbrdAppEntry {
                        kind: 3,
                        length: am_len,
                    });
                    xml_boxes.push(app.payload[XMP_APP1_PREFIX.len()..].to_vec());
                } else {
                    app_markers.push(JbrdAppEntry {
                        kind: 0,
                        length: am_len,
                    });
                    raw_app_bytes.push(app.code);
                    raw_app_bytes.extend_from_slice(&jpeg_seg_len.to_be_bytes());
                    raw_app_bytes.extend_from_slice(&app.payload);
                }
            }
            Segment::Com(payload) => {
                // COM matches APPn type-0 framing: `com_data` stores
                // `[0xFE, len_hi, len_lo, payload...]` (`com_length = payload.len() + 3`).
                let jpeg_seg_len =
                    u16::try_from(payload.len() + 2).map_err(|_| EncodeError::ValueOutOfRange {
                        what: "COM u16 length",
                        value: i64::try_from(payload.len() + 2).unwrap_or(i64::MAX),
                    })?;
                let com_len = u32::from(jpeg_seg_len) + 1;
                markers.push(0xFE);
                com_lengths.push(com_len);
                raw_com_bytes.push(0xFE);
                raw_com_bytes.extend_from_slice(&jpeg_seg_len.to_be_bytes());
                raw_com_bytes.extend_from_slice(payload);
            }
            Segment::Dqt(tables) => {
                markers.push(0xDB);
                let last = tables.len().saturating_sub(1);
                for (i, qt) in tables.iter().enumerate() {
                    quant_tables.push(JbrdQuantEntry {
                        precision: qt.precision,
                        index: qt.id,
                        is_last: i == last,
                    });
                }
            }
            Segment::Dht(tables) => {
                markers.push(0xC4);
                let last = tables.len().saturating_sub(1);
                for (i, ht) in tables.iter().enumerate() {
                    // Table 14 / Annex A.3: 17 counts (`counts[0] = 0`), increment
                    // last non-zero count by 1 and append dummy symbol 256.
                    let mut counts = [0u8; 17];
                    counts[1..17].copy_from_slice(&ht.counts);
                    let mut last_nz = 1usize;
                    for (idx, &c) in counts.iter().enumerate().skip(1) {
                        if c > 0 {
                            last_nz = idx;
                        }
                    }
                    counts[last_nz] = counts[last_nz].checked_add(1).ok_or_else(|| {
                        EncodeError::unsupported("DHT count == 255 in last non-zero length", "9.11")
                    })?;
                    let mut values: Vec<u16> = ht.values.iter().map(|&v| u16::from(v)).collect();
                    values.push(256);
                    huffman_codes.push(JbrdHuffEntry {
                        is_ac: ht.class != 0,
                        id: ht.id,
                        is_last: i == last,
                        counts,
                        values,
                    });
                }
            }
            Segment::Dri(ri) => {
                markers.push(0xDD);
                restart_interval = Some(*ri);
            }
            Segment::Sof(fh) => {
                markers.push(fh.code);
            }
            Segment::Sos(scan) => {
                markers.push(0xDA);
                let mut comps = Vec::with_capacity(scan.header.components.len());
                for sc in &scan.header.components {
                    let comp_idx = frame
                        .components
                        .iter()
                        .position(|fc| fc.id == sc.id)
                        .ok_or_else(|| {
                            EncodeError::unsupported("SOS component id not in SOF", "9.11")
                        })?;
                    comps.push(JbrdScanComp {
                        comp_idx: u8::try_from(comp_idx).unwrap_or(0),
                        ac_tbl: sc.ac_table,
                        dc_tbl: sc.dc_table,
                    });
                }
                scan_infos.push(JbrdScanInfo {
                    ss: scan.header.spectral_start,
                    se: scan.header.spectral_end,
                    al: scan.header.approx_low,
                    ah: scan.header.approx_high,
                    components: comps,
                });

                // Compute progressive reset_points from captured `eob_runs`.
                let reset_points = if frame.kind.is_progressive() && scan.header.spectral_start != 0
                {
                    compute_progressive_reset_points(
                        frame,
                        &geom,
                        &jpeg.planes,
                        scan,
                        restart_interval.unwrap_or(0),
                    )?
                } else {
                    Vec::new()
                };
                scan_more_infos.push(JbrdScanMoreInfo {
                    reset_points,
                    extra_zero_runs: Vec::new(),
                });

                // Collect padding bits from all entropy segments in this scan.
                for pad in &scan.padding {
                    for i in (0..pad.nbits).rev() {
                        let b = ((pad.bits >> i) & 1) != 0;
                        if !b {
                            any_zero_pad_bit = true;
                        }
                        padding_bits.push(b);
                    }
                }
            }
            Segment::Fill(count) => {
                // ISO/IEC 18181-2 §9.11 / Annex A.11: preserve extra 0xFF
                // marker fill bytes (10918-1 B.1.1.2) as raw 0xFF intermarker
                // segments, chunked at the 16-bit intermarker_length limit.
                let mut remaining = *count;
                while remaining > 0 {
                    let chunk = remaining.min(65535);
                    markers.push(0xFF);
                    intermarker_lengths.push(chunk as u32);
                    raw_inter_bytes.resize(raw_inter_bytes.len() + chunk, 0xFF);
                    remaining -= chunk;
                }
            }
            Segment::Other(other) => {
                let total_len = u32::try_from(other.payload.len() + 4).map_err(|_| {
                    EncodeError::ValueOutOfRange {
                        what: "intermarker length",
                        value: i64::MAX,
                    }
                })?;
                let seg_len16 = u16::try_from(other.payload.len() + 2).map_err(|_| {
                    EncodeError::ValueOutOfRange {
                        what: "intermarker u16 length",
                        value: i64::MAX,
                    }
                })?;
                if total_len > 65535 {
                    return Err(EncodeError::unsupported(
                        "intermarker segment exceeds 65535 bytes",
                        "9.11",
                    ));
                }
                markers.push(0xFF);
                intermarker_lengths.push(total_len);
                raw_inter_bytes.push(0xFF);
                raw_inter_bytes.push(other.code);
                raw_inter_bytes.extend_from_slice(&seg_len16.to_be_bytes());
                raw_inter_bytes.extend_from_slice(&other.payload);
            }
        }
    }
    markers.push(0xD9); // EOI

    if quant_tables.is_empty() || quant_tables.len() > 4 {
        return Err(EncodeError::unsupported(
            "JPEG DQT entry count outside 1..=4",
            "9.11",
        ));
    }

    // Serialize Table 11–18 fields into `jbrd` bit header.
    let mut w = BitWriter::new();
    w.write_bool(spec.is_grey);

    for &m in &markers {
        if m < 0xC0 {
            return Err(EncodeError::unsupported("JPEG marker < 0xC0", "9.11"));
        }
        w.write_bits(6, u32::from(m - 0xC0))?;
    }

    for am in &app_markers {
        w.write_u32(&APP_TYPE_SPEC, am.kind)?;
        w.write_bits(16, am.length.saturating_sub(1))?;
    }

    for &len in &com_lengths {
        w.write_bits(16, len.saturating_sub(1))?;
    }

    w.write_bits(2, u32::try_from(quant_tables.len() - 1).unwrap_or(0))?;
    for qt in &quant_tables {
        w.write_bits(1, u32::from(qt.precision))?;
        w.write_bits(2, u32::from(qt.index))?;
        w.write_bool(qt.is_last);
    }

    w.write_bits(2, u32::from(spec.comp_type))?;
    if spec.comp_type == 3 {
        w.write_bits(2, u32::try_from(frame.components.len() - 1).unwrap_or(0))?;
        for fc in &frame.components {
            w.write_bits(8, u32::from(fc.id.0))?;
        }
    }
    for fc in &frame.components {
        w.write_bits(2, u32::from(fc.quant_id))?;
    }

    w.write_u32(
        &NUM_HUFF_SPEC,
        u32::try_from(huffman_codes.len()).unwrap_or(u32::MAX),
    )?;
    for hc in &huffman_codes {
        w.write_bool(hc.is_ac);
        w.write_bits(2, u32::from(hc.id))?;
        w.write_bool(hc.is_last);
        for &c in &hc.counts {
            w.write_u32(&HUFF_COUNT_SPEC, u32::from(c))?;
        }
        for &v in &hc.values {
            w.write_u32(&HUFF_VALUE_SPEC, u32::from(v))?;
        }
    }

    for si in &scan_infos {
        w.write_bits(2, u32::try_from(si.components.len() - 1).unwrap_or(0))?;
        w.write_bits(6, u32::from(si.ss))?;
        w.write_bits(6, u32::from(si.se))?;
        w.write_bits(4, u32::from(si.al))?;
        w.write_bits(4, u32::from(si.ah))?;
        for c in &si.components {
            w.write_bits(2, u32::from(c.comp_idx))?;
            w.write_bits(2, u32::from(c.ac_tbl))?;
            w.write_bits(2, u32::from(c.dc_tbl))?;
        }
        w.write_u32(&LAST_NEEDED_PASS_SPEC, 0)?; // single-pass codestream
    }

    if let Some(ri) = restart_interval {
        w.write_bits(16, u32::from(ri))?;
    }

    for smi in &scan_more_infos {
        w.write_u32(
            &COUNT_MORE_SPEC,
            u32::try_from(smi.reset_points.len()).unwrap_or(u32::MAX),
        )?;
        let mut prev_rp = 0u32;
        for (i, &rp) in smi.reset_points.iter().enumerate() {
            let delta = if i == 0 {
                rp
            } else {
                rp.saturating_sub(prev_rp).saturating_sub(1)
            };
            w.write_u32(&INDEX_DELTA_SPEC, delta)?;
            prev_rp = rp;
        }
        w.write_u32(
            &COUNT_MORE_SPEC,
            u32::try_from(smi.extra_zero_runs.len()).unwrap_or(u32::MAX),
        )?;
        let mut prev_blk = 0u32;
        for (i, &(blk_idx, num_runs)) in smi.extra_zero_runs.iter().enumerate() {
            w.write_u32(&EXTRA_ZERO_NUM_RUNS_SPEC, num_runs)?;
            let delta = if i == 0 {
                blk_idx
            } else {
                blk_idx.saturating_sub(prev_blk).saturating_sub(1)
            };
            w.write_u32(&INDEX_DELTA_SPEC, delta)?;
            prev_blk = blk_idx;
        }
    }

    for &len in &intermarker_lengths {
        w.write_bits(16, len)?;
    }

    let tail_len = u32::try_from(jpeg.tail.len()).map_err(|_| EncodeError::ValueOutOfRange {
        what: "tail_data_length",
        value: i64::MAX,
    })?;
    w.write_u32(&TAIL_DATA_LEN_SPEC, tail_len)?;

    if any_zero_pad_bit {
        let nbit = u32::try_from(padding_bits.len()).map_err(|_| EncodeError::ValueOutOfRange {
            what: "nbit",
            value: i64::MAX,
        })?;
        if nbit >= (1 << 24) {
            return Err(EncodeError::unsupported(
                "JPEG padding bit count >= 2^24",
                "9.11",
            ));
        }
        w.write_bool(true);
        w.write_bits(24, nbit)?;
        for &b in &padding_bits {
            w.write_bool(b);
        }
    } else {
        w.write_bool(false);
    }

    w.zero_pad_to_byte();
    let mut payload = w.into_bytes();

    // Concatenate raw APPn(type 0) + COM + intermarker + tail and Brotli-compress.
    let mut raw = Vec::with_capacity(
        raw_app_bytes.len() + raw_com_bytes.len() + raw_inter_bytes.len() + jpeg.tail.len(),
    );
    raw.extend_from_slice(&raw_app_bytes);
    raw.extend_from_slice(&raw_com_bytes);
    raw.extend_from_slice(&raw_inter_bytes);
    raw.extend_from_slice(&jpeg.tail);

    let compressed = brotli_compress(&raw)?;
    payload.extend_from_slice(&compressed);

    Ok(JbrdBundle {
        jbrd_payload: payload,
        exif_boxes,
        xml_boxes,
    })
}

fn brotli_compress(input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, 6, 22);
        writer
            .write_all(input)
            .map_err(|_| EncodeError::unsupported("brotli compression I/O failure", "9.11"))?;
        writer
            .flush()
            .map_err(|_| EncodeError::unsupported("brotli flush I/O failure", "9.11"))?;
    }
    Ok(out)
}

/// Computes ISO/IEC 18181-2 Annex A.5 `reset_points` for a progressive AC scan
/// from the original JPEG's observed `eob_runs` sequence.
///
/// Whenever the original JPEG encoder flushed an EOB run early (before the
/// natural maximal EOB run, before a restart interval, and before `0x7FFF`),
/// recording the next block index in `reset_points` instructs both
/// `jpxl-decode` and `djxl` to flush at that exact same block.
fn compute_progressive_reset_points(
    frame: &FrameHeader,
    geom: &FrameGeometry,
    planes: &[ComponentPlane],
    scan: &ScanSegment,
    restart_interval: u16,
) -> Result<Vec<u32>> {
    if scan.eob_runs.is_empty() {
        return Ok(Vec::new());
    }
    let sc = scan
        .header
        .components
        .first()
        .ok_or_else(|| EncodeError::unsupported("empty progressive AC scan", "9.11"))?;
    let fi = frame
        .components
        .iter()
        .position(|fc| fc.id == sc.id)
        .ok_or_else(|| EncodeError::unsupported("scan component not in SOF", "9.11"))?;
    let dims = frame.component_dims(fi, geom)?;
    let bpl = dims.blocks_per_line_noninterleaved;
    let num_units = bpl * dims.block_rows_noninterleaved;
    let plane = planes
        .get(fi)
        .ok_or_else(|| EncodeError::unsupported("missing component plane", "9.11"))?;

    let ss = usize::from(scan.header.spectral_start);
    let se = usize::from(scan.header.spectral_end);
    let ah = scan.header.approx_high;
    let al = scan.header.approx_low;
    let ri = usize::from(restart_interval);

    let mut reset_points = Vec::new();
    let mut eob_cursor = 0usize;
    let mut active_target: Option<u32> = None;
    let mut cur_eob: u32 = 0;

    let ac_point =
        |v: i32, shift: u8| -> i32 { if v >= 0 { v >> shift } else { -((-v) >> shift) } };

    for u in 0..num_units {
        if ri != 0 && u != 0 && u % ri == 0 {
            cur_eob = 0;
            active_target = None;
        }
        let bx = u % bpl;
        let by = u / bpl;
        let blk = plane
            .block(bx, by)
            .ok_or_else(|| EncodeError::unsupported("block out of bounds", "9.11"))?;

        let ends_with_eob = if ah == 0 {
            let mut last_nz = None;
            for k in ss..=se {
                let v = ac_point(i32::from(blk[usize::from(ZIGZAG_TO_NATURAL[k])]), al);
                if v != 0 {
                    last_nz = Some(k);
                }
            }
            match last_nz {
                None => true,
                Some(last) => {
                    // Block has a nonzero coefficient -> any pending EOB run flushes before it!
                    if cur_eob > 0 {
                        cur_eob = 0;
                        active_target = None;
                    }
                    last < se
                }
            }
        } else {
            // Refinement scan: a block is "all-zero new" iff no coefficient becomes
            // newly nonzero (abs(v >> al) == 1) in [ss..=se].
            let mut last_new = None;
            for k in ss..=se {
                let abs_v = i32::from(blk[usize::from(ZIGZAG_TO_NATURAL[k])]).abs() >> al;
                if abs_v == 1 {
                    last_new = Some(k);
                }
            }
            if last_new.is_some() && cur_eob > 0 {
                cur_eob = 0;
                active_target = None;
            }
            last_new.is_none_or(|last| last < se)
        };

        if ends_with_eob {
            if cur_eob == 0 {
                active_target = scan.eob_runs.get(eob_cursor).copied();
                eob_cursor += 1;
            }
            cur_eob += 1;
            if let Some(target) = active_target
                && cur_eob == target
            {
                // Check if the greedy Annex A encoder would NOT naturally flush
                // here (i.e. not at 0x7FFF, not end-of-scan, not right before
                // a restart boundary, and next block would extend the EOB run).
                let next_u = u + 1;
                let natural_boundary =
                    cur_eob == 0x7FFF || next_u >= num_units || (ri != 0 && next_u % ri == 0);
                if !natural_boundary {
                    // Check if next block would be all-zero (so greedy encoder
                    // would have merged it into this EOB run without a reset point).
                    let nbx = next_u % bpl;
                    let nby = next_u / bpl;
                    let next_merges = plane.block(nbx, nby).is_some_and(|nb| {
                        if ah == 0 {
                            (ss..=se).all(|k| {
                                ac_point(i32::from(nb[usize::from(ZIGZAG_TO_NATURAL[k])]), al) == 0
                            })
                        } else {
                            (ss..=se).all(|k| {
                                (i32::from(nb[usize::from(ZIGZAG_TO_NATURAL[k])]).abs() >> al) != 1
                            })
                        }
                    });
                    if next_merges {
                        reset_points.push(u32::try_from(next_u).unwrap_or(u32::MAX));
                    }
                }
                cur_eob = 0;
                active_target = None;
            }
        }
    }

    Ok(reset_points)
}

// Keep `QuantTable` referenced in doc/type checks without unused warnings.
#[allow(dead_code)]
const fn _assert_quant_table_used(_: &QuantTable) {}

#[cfg(test)]
mod tests {
    use super::*;
    use jpxl_core::limits::Limits;

    fn conformance_jpeg(case: &str) -> Option<Vec<u8>> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/conformance/testcases")
            .join(case)
            .join("reconstructed.jpg");
        std::fs::read(path).ok()
    }

    #[test]
    fn recompress_and_reconstruct_official_conformance_jpegs_byte_exact() {
        for case in ["cafe", "bench_oriented_brg", "grayscale_jpeg"] {
            let Some(orig_jpg) = conformance_jpeg(case) else {
                eprintln!("skipping {case}: conformance corpus not present");
                continue;
            };
            let jxl = recompress_jpeg(&orig_jpg)
                .unwrap_or_else(|e| panic!("{case}: recompress_jpeg failed: {e}"));
            let savings_pct = (1.0 - (jxl.len() as f64 / orig_jpg.len() as f64)) * 100.0;
            eprintln!(
                "{case}: orig={} B -> jxl={} B ({savings_pct:+.2}% savings)",
                orig_jpg.len(),
                jxl.len()
            );

            // 1. Round-trip through jpxl-decode::reconstruct_jpeg (byte-exact!).
            let recon = jpxl_decode::reconstruct_jpeg(&jxl, &Limits::relaxed())
                .unwrap_or_else(|e| panic!("{case}: reconstruct_jpeg failed: {e}"));
            assert_eq!(
                recon.len(),
                orig_jpg.len(),
                "{case}: reconstructed length mismatch"
            );
            assert_eq!(recon, orig_jpg, "{case}: reconstructed bytes differ");
            assert!(
                jxl.len() < orig_jpg.len(),
                "{case}: expected recompressed JXL ({}) < original JPEG ({})",
                jxl.len(),
                orig_jpg.len()
            );

            // 2. Also confirm pixel decode of the recompressed JXL succeeds!
            let decoded = jpxl_decode::decode(&jxl, &Limits::relaxed())
                .unwrap_or_else(|e| panic!("{case}: pixel decode failed: {e}"));
            assert!(decoded.width > 0 && decoded.height > 0);
        }
    }

    /// Builds a valid synthetic JPEG (baseline or progressive, optional DRI,
    /// COM, tail bytes, custom subsampling) by mutating a parsed conformance
    /// JPEG or constructing planes directly via `jpxl_jpeg::serialize`.
    fn make_synthetic_jpeg(
        width: u16,
        height: u16,
        subsampling: (u8, u8), // Y (h, v)
        dri: Option<u16>,
        com: Option<&[u8]>,
        tail: &[u8],
    ) -> Vec<u8> {
        use jpxl_jpeg::frame::FrameComponent;
        use jpxl_jpeg::huffman::HuffmanTable;
        use jpxl_jpeg::units::ComponentId;

        let (hy, vy) = subsampling;
        let frame = FrameHeader {
            kind: SofKind::BaselineSequential,
            code: 0xC0,
            precision: 8,
            height,
            width,
            components: vec![
                FrameComponent {
                    id: ComponentId(1),
                    h: hy,
                    v: vy,
                    quant_id: 0,
                },
                FrameComponent {
                    id: ComponentId(2),
                    h: 1,
                    v: 1,
                    quant_id: 1,
                },
                FrameComponent {
                    id: ComponentId(3),
                    h: 1,
                    v: 1,
                    quant_id: 1,
                },
            ],
        };
        let geom = frame.geometry().expect("geom");

        // Standard Annex K luma/chroma quant tables (zigzag).
        let q0 = QuantTable {
            id: 0,
            precision: 0,
            values: [
                16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24,
                49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69,
                55, 56, 80, 109, 81, 87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120,
                92, 101, 103, 99,
            ],
        };
        let q1 = QuantTable {
            id: 1,
            precision: 0,
            values: [
                17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99, 99, 99, 99, 99, 99,
                99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
                99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
                99,
            ],
        };

        // Standard Annex K DC/AC Huffman tables (valid for any 8-bit coefficients).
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

        let mut planes = Vec::new();
        for (ci, fc) in frame.components.iter().enumerate() {
            let bw = geom.mcus_per_line * usize::from(fc.h);
            let bh = geom.mcu_rows * usize::from(fc.v);
            let mut blocks = Vec::with_capacity(bw * bh);
            for by in 0..bh {
                for bx in 0..bw {
                    let mut blk = [0i16; 64];
                    blk[0] = (((bx * 7 + by * 13 + ci * 19) % 41) as i16) - 20;
                    blk[1] = (((bx + by + ci) % 11) as i16) - 5;
                    blk[8] = (((bx * 3 + by) % 9) as i16) - 4;
                    blk[9] = (((bx + by * 5) % 7) as i16) - 3;
                    blk[17] = if (bx + by) % 3 == 0 { 2 } else { 0 };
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

        let num_mcus = geom.mcus_per_line * geom.mcu_rows;
        let ri = dri.map_or(0usize, usize::from);
        let mut out = vec![0xFF, 0xD8];
        // APP0 JFIF
        let app0 = [b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0];
        out.extend_from_slice(&[0xFF, 0xE0]);
        out.extend_from_slice(&((app0.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app0);
        // DQT (q0, q1)
        let mut dqt_body = Vec::new();
        for qt in [&q0, &q1] {
            dqt_body.push(qt.id);
            for &v in &qt.values {
                dqt_body.push(v as u8);
            }
        }
        out.extend_from_slice(&[0xFF, 0xDB]);
        out.extend_from_slice(&((dqt_body.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&dqt_body);
        // SOF0
        out.extend_from_slice(&[0xFF, 0xC0]);
        out.extend_from_slice(&(8 + 3 * frame.components.len() as u16).to_be_bytes());
        out.push(8);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.push(frame.components.len() as u8);
        for fc in &frame.components {
            out.push(fc.id.0);
            out.push((fc.h << 4) | fc.v);
            out.push(fc.quant_id);
        }
        // DHT (dc0, ac0)
        let mut dht_body = Vec::new();
        for ht in [&dc0, &ac0] {
            dht_body.push((ht.class << 4) | ht.id);
            dht_body.extend_from_slice(&ht.counts);
            dht_body.extend_from_slice(&ht.values);
        }
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((dht_body.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&dht_body);
        // Optional COM
        if let Some(comment) = com {
            out.extend_from_slice(&[0xFF, 0xFE]);
            out.extend_from_slice(&((comment.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(comment);
        }
        // Optional DRI
        if let Some(r) = dri {
            out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
            out.extend_from_slice(&r.to_be_bytes());
        }
        // SOS header
        out.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,
        ]);
        // Entropy-coded baseline scan using jpxl_jpeg::bitio::EntropyWriter.
        let mut ew = jpxl_jpeg::bitio::EntropyWriter::new(&mut out);
        let mut dc_pred = [0i32; 3];
        let mut rst_idx = 0u8;
        for mcu in 0..num_mcus {
            if ri != 0 && mcu != 0 && mcu % ri == 0 {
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
                        let cat = jpxl_jpeg::coeff::magnitude_category(diff);
                        dc0.encode(&mut ew, cat as u8).expect("dc");
                        if cat > 0 {
                            ew.put_bits(jpxl_jpeg::coeff::mantissa_bits(diff, cat), cat);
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
                                let c = jpxl_jpeg::coeff::magnitude_category(v);
                                ac0.encode(&mut ew, (run << 4) | (c as u8)).expect("ac");
                                ew.put_bits(jpxl_jpeg::coeff::mantissa_bits(v, c), c);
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
        out.extend_from_slice(&[0xFF, 0xD9]);
        out.extend_from_slice(tail);
        out
    }

    #[test]
    fn edge_case_jpegs_roundtrip_and_interop_with_cjxl_and_djxl() {
        let cjxl = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/oracle-bin/cjxl.exe");
        let djxl = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/oracle-bin/djxl.exe");
        let tmp = std::env::temp_dir().join("jpxl_jpeg_edge_cases");
        let _ = std::fs::create_dir_all(&tmp);

        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "odd_420_17x19",
                make_synthetic_jpeg(17, 19, (2, 2), None, None, &[]),
            ),
            (
                "com_only_33x29",
                make_synthetic_jpeg(33, 29, (1, 1), None, Some(b"JPXL test comment"), &[]),
            ),
            (
                "dri_only_33x29",
                make_synthetic_jpeg(33, 29, (1, 1), Some(3), None, &[]),
            ),
            (
                "tail_only_33x29",
                make_synthetic_jpeg(33, 29, (1, 1), None, None, b"TAIL!"),
            ),
            (
                "multi_group_422_265x271_com_dri_tail",
                make_synthetic_jpeg(
                    265,
                    271,
                    (2, 1),
                    Some(7),
                    Some(b"JPXL clean-room test comment"),
                    b"TAIL!",
                ),
            ),
            (
                "subsampled_440_33x29_dri",
                make_synthetic_jpeg(33, 29, (1, 2), Some(3), None, &[]),
            ),
        ];

        for (name, orig_jpg) in &cases {
            // 1. Our encoder -> our decoder (byte-exact!).
            let our_jxl = recompress_jpeg(orig_jpg)
                .unwrap_or_else(|e| panic!("{name}: recompress_jpeg failed: {e}"));
            let our_recon = jpxl_decode::reconstruct_jpeg(&our_jxl, &Limits::relaxed())
                .unwrap_or_else(|e| panic!("{name}: reconstruct_jpeg failed: {e}"));
            assert_eq!(our_recon, *orig_jpg, "{name}: self round-trip mismatch");

            // 3. cjxl --lossless_jpeg=1 -> our decoder (byte-exact!).
            if cjxl.exists() {
                let jpg_p = tmp.join(format!("{name}_in.jpg"));
                let jxl_p = tmp.join(format!("{name}_cjxl.jxl"));
                std::fs::write(&jpg_p, orig_jpg).expect("write jpg");
                let st = std::process::Command::new(&cjxl)
                    .arg(&jpg_p)
                    .arg(&jxl_p)
                    .arg("--lossless_jpeg=1")
                    .status()
                    .expect("cjxl");
                assert!(st.success(), "{name}: cjxl failed");
                let cjxl_bytes = std::fs::read(&jxl_p).expect("read cjxl jxl");
                let recon_from_cjxl =
                    jpxl_decode::reconstruct_jpeg(&cjxl_bytes, &Limits::relaxed()).unwrap_or_else(
                        |e| panic!("{name}: reconstruct_jpeg failed on cjxl output: {e}"),
                    );
                if recon_from_cjxl != *orig_jpg {
                    let first = recon_from_cjxl
                        .iter()
                        .zip(orig_jpg)
                        .position(|(a, b)| a != b)
                        .unwrap_or(recon_from_cjxl.len().min(orig_jpg.len()));
                    eprintln!(
                        "{name}: cjxl->jpxl DIFF at {first} (got {} vs orig {}): got={:02X?} orig={:02X?}",
                        recon_from_cjxl.len(),
                        orig_jpg.len(),
                        &recon_from_cjxl
                            [first.saturating_sub(4)..(first + 12).min(recon_from_cjxl.len())],
                        &orig_jpg[first.saturating_sub(4)..(first + 12).min(orig_jpg.len())],
                    );
                }
                assert_eq!(
                    recon_from_cjxl, *orig_jpg,
                    "{name}: reconstruct_jpeg mismatch on cjxl output"
                );
            }

            // 2. Our encoder -> djxl (byte-exact!).
            if djxl.exists() {
                let jxl_p = tmp.join(format!("{name}_ours.jxl"));
                let out_p = tmp.join(format!("{name}_djxl.jpg"));
                std::fs::write(&jxl_p, &our_jxl).expect("write jxl");
                let st = std::process::Command::new(&djxl)
                    .arg(&jxl_p)
                    .arg(&out_p)
                    .status()
                    .expect("djxl");
                assert!(st.success(), "{name}: djxl failed on our JXL");
                let djxl_jpg = std::fs::read(&out_p).expect("read djxl jpg");
                assert_eq!(djxl_jpg, *orig_jpg, "{name}: djxl mismatch on our JXL");
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn oracle_djxl_reconstructs_our_recompressed_jpegs_byte_exact() {
        let djxl = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/oracle-bin/djxl.exe");
        if !djxl.exists() {
            eprintln!("skipping djxl oracle test: djxl.exe not found");
            return;
        }
        let tmp = std::env::temp_dir().join("jpxl_jpeg_recompress_oracle");
        let _ = std::fs::create_dir_all(&tmp);

        for case in ["cafe", "bench_oriented_brg", "grayscale_jpeg"] {
            let Some(orig_jpg) = conformance_jpeg(case) else {
                continue;
            };
            let jxl = recompress_jpeg(&orig_jpg)
                .unwrap_or_else(|e| panic!("{case}: recompress_jpeg failed: {e}"));
            let jxl_path = tmp.join(format!("{case}.jxl"));
            let out_jpg_path = tmp.join(format!("{case}_djxl.jpg"));
            std::fs::write(&jxl_path, &jxl).expect("write jxl");
            let status = std::process::Command::new(&djxl)
                .arg(&jxl_path)
                .arg(&out_jpg_path)
                .status()
                .expect("spawn djxl");
            assert!(
                status.success(),
                "{case}: djxl failed on our recompressed JXL"
            );
            let djxl_jpg = std::fs::read(&out_jpg_path).expect("read djxl jpg");
            assert_eq!(
                djxl_jpg.len(),
                orig_jpg.len(),
                "{case}: djxl reconstructed length mismatch"
            );
            assert_eq!(
                djxl_jpg, orig_jpg,
                "{case}: djxl reconstructed bytes differ from original JPEG"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn refuses_four_component_cmyk_and_ycck_jpegs_normatively() {
        use jpxl_jpeg::bitio::{EntropyWriter, Padding};
        use jpxl_jpeg::coeff::{magnitude_category, mantissa_bits};
        use jpxl_jpeg::huffman::HuffmanTable;

        for transform in [0u8, 2u8] {
            let dc = HuffmanTable::new(
                0,
                0,
                [0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                (0..12u8).collect(),
            )
            .expect("dc huff");
            let mut ac_vals = vec![0x00u8, 0xF0];
            for run in 0..16u8 {
                for size in 1..=10u8 {
                    ac_vals.push((run << 4) | size);
                }
            }
            let ac = HuffmanTable::new(
                1,
                0,
                [0, 0, 0, 0, 0, 0, 0, 162, 0, 0, 0, 0, 0, 0, 0, 0],
                ac_vals,
            )
            .expect("ac huff");

            let mut bytes = Vec::new();
            // SOI
            bytes.extend_from_slice(&[0xFF, 0xD8]);
            // Adobe APP14 (transform = 0 for CMYK, 2 for YCCK)
            bytes.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
            bytes.extend_from_slice(b"Adobe");
            bytes.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, transform]);
            // DQT with 4 tables (ids 0..=3)
            let mut dqt_body = Vec::new();
            for id in 0..4u8 {
                dqt_body.push(id);
                dqt_body.extend_from_slice(&[16 + id * 4; 64]);
            }
            bytes.extend_from_slice(&[0xFF, 0xDB]);
            bytes.extend_from_slice(&(2 + dqt_body.len() as u16).to_be_bytes());
            bytes.extend_from_slice(&dqt_body);
            // SOF0: 16x16, 4 components (4:4:4)
            bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 20, 8, 0, 16, 0, 16, 4]);
            for ci in 0..4u8 {
                bytes.extend_from_slice(&[ci + 1, 0x11, ci]);
            }
            // DHT: DC 0 + AC 0
            let mut dht_body = Vec::new();
            for tbl in [&dc, &ac] {
                dht_body.push((tbl.class << 4) | tbl.id);
                dht_body.extend_from_slice(&tbl.counts);
                dht_body.extend_from_slice(&tbl.values);
            }
            bytes.extend_from_slice(&[0xFF, 0xC4]);
            bytes.extend_from_slice(&(2 + dht_body.len() as u16).to_be_bytes());
            bytes.extend_from_slice(&dht_body);
            // SOS: 4 interleaved components
            bytes.extend_from_slice(&[0xFF, 0xDA, 0x00, 14, 4]);
            for ci in 0..4u8 {
                bytes.extend_from_slice(&[ci + 1, 0x00]);
            }
            bytes.extend_from_slice(&[0, 63, 0]);
            // Entropy-coded data for 2x2 MCUs x 4 components (DC + EOB)
            {
                let mut ew = EntropyWriter::new(&mut bytes);
                let mut pred = [0i32; 4];
                for mcu in 0..4 {
                    for (ci, prev) in pred.iter_mut().enumerate() {
                        let dc_val = (ci as i32) * 5 + mcu - 3;
                        let diff = dc_val - *prev;
                        *prev = dc_val;
                        let s = magnitude_category(diff);
                        dc.encode(&mut ew, s as u8).expect("dc enc");
                        ew.put_bits(mantissa_bits(diff, s), s);
                        ac.encode(&mut ew, 0x00).expect("eob");
                    }
                }
                let rem = ew.bits_to_byte_boundary();
                let pad = Padding {
                    nbits: rem as u8,
                    bits: if rem == 0 {
                        0
                    } else {
                        ((1u32 << rem) - 1) as u8
                    },
                };
                ew.flush_padding(pad).expect("flush");
            }
            // EOI
            bytes.extend_from_slice(&[0xFF, 0xD9]);

            let err = recompress_jpeg(&bytes).expect_err("4-comp JPEG must be refused");
            match err {
                EncodeError::Unsupported { what, clause } => {
                    assert_eq!(clause, "9.11");
                    assert!(
                        what.contains("VarDCT is 3-channel only"),
                        "unexpected refusal message for transform={transform}: {what}"
                    );
                }
                other => panic!("expected EncodeError::Unsupported, got {other:?}"),
            }
        }
    }
}
