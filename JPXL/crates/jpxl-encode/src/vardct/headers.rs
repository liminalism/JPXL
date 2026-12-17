//! `ImageMetadata` and `FrameHeader` for a kVarDCT frame (18181-1 D.3, F.2).
//!
//! # Why `all_default` *is* usable here, unlike the modular track
//!
//! [`crate::headers`] explains at length why a modular frame cannot use
//! Table D.3's one-bit `all_default`: the defaults describe an **XYB-encoded
//! sRGB 8-bit** image, and a non-XYB frame breaks the very first row. This
//! slice encodes exactly that default image, so the whole bundle collapses to
//! two bits — `all_default`, then the unconditional `default_m` — and every
//! row it stands for is one this encoder wanted anyway:
//!
//! | Row | Default | Wanted |
//! |---|---|---|
//! | `extra_fields` | false | no orientation, preview, animation, tone mapping |
//! | `bit_depth` | 8-bit integer | the source is RGB8 |
//! | `modular_16bit_buffers` | true | no modular colour data at all |
//! | `num_extra` | 0 | no extra channels |
//! | `xyb_encoded` | true | the point of the slice |
//! | `colour_encoding` | sRGB, D65, kRelative | the source is sRGB |
//! | `default_m` | set | the L.2.1 opsin matrix and the K.2 weights |
//!
//! `tone_mapping` is guarded by `extra_fields`, so `intensity_target` keeps its
//! nominal 255 and L.2.2's `itscale` is exactly 1 — which is what makes the
//! forward opsin transform in `jpxl-core` the exact inverse of what the
//! decoder will run.
//!
//! # The frame header is not defaultable
//!
//! Table F.2's `all_default` would give a kVarDCT frame already, but it also
//! gives `flags == 0` and the Table J.1 restoration defaults, and this slice
//! needs neither: **`kSkipAdaptiveLFSmoothing` is set** and both filters are
//! off. So every row is written out.
//!
//! `kSkipAdaptiveLFSmoothing` is the load-bearing one. I.5.2's smoothing pass
//! is a 3x3 weighted average over the whole frame's LF image with a
//! data-dependent gate; an encoder that left it on would have to *invert* it to
//! know what LF integers reconstruct to, and there is no reason to: the flag
//! exists precisely so an encoder can decline. Setting it makes LF
//! quantization a per-block scalar problem with an exact inverse.
//!
//! # `group_size_shift` is absent, not chosen
//!
//! Table F.2 reads `group_size_shift` only when `encoding == kModular`. A
//! kVarDCT frame therefore always has `group_dim == 256` and an LF group of
//! 2048x2048, whatever a plan would like. [`write_frame_header`] rejects a
//! request for anything else rather than writing a field that does not exist.

use jpxl_bitstream::{BitWriter, U32Dist, U32Spec};

use crate::error::{EncodeError, Result};
use crate::headers::write_size_header;
use crate::vardct::plan::RestorationDecision;

/// 18181-1 D.1: the signature as a `u(16)` value, i.e. `FF 0A` read LSB-first.
const SIGNATURE: u32 = 0x0AFF;

/// 18181-1 F.2: `U32(1, 2, 4, 8)` for `upsampling`.
const UPSAMPLING_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::Val(4),
    U32Dist::Val(8),
]);

/// 18181-1 F.6: `U32(1, 2, 3, 4 + u(3))` for `num_passes`.
const NUM_PASSES_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::Val(3),
    U32Dist::BitsOffset { bits: 3, offset: 4 },
]);

/// 18181-1 F.8: `U32(0, 1, 2, 3 + u(2))` for `blending_info.mode`.
const BLEND_MODE_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::BitsOffset { bits: 2, offset: 3 },
]);

/// 18181-1 F.2: `U32(0, u(4), 16 + u(5), 48 + u(10))` for `name_len`.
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

/// 18181-1 D.7: `U32(8, 10, 12, 1 + u(6))`, the integer-sample bit depth.
const INT_BPS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(8),
    U32Dist::Val(10),
    U32Dist::Val(12),
    U32Dist::BitsOffset { bits: 6, offset: 1 },
]);

/// 18181-1 D.7: `U32(32, 16, 24, 1 + u(6))`, the float-sample bit depth.
const FLOAT_BPS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(32),
    U32Dist::Val(16),
    U32Dist::Val(24),
    U32Dist::BitsOffset { bits: 6, offset: 1 },
]);

/// 18181-1 B.2.6: `Enum(x)` is `U32(0, 1, 2 + u(4), 18 + u(6))`.
const ENUM_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 4, offset: 2 },
    U32Dist::BitsOffset {
        bits: 6,
        offset: 18,
    },
]);

/// Sentinel `bits_per_sample` value selecting IEEE-754 binary32 linear-sRGB
/// (`float_sample = true, bits_per_sample = 32, exp_bits = 8` and
/// `TransferFunction::Linear`). Integer bit depths in 18181-1 D.3.5 are bounded
/// to `1..=31`, so `32` is unambiguously binary32 float.
pub const FLOAT32_LINEAR_BITS_PER_SAMPLE: u32 = 32;

/// 18181-1 D.3: `U32(0, 1, 2 + u(4), 1 + u(12))` for `num_extra`.
const NUM_EXTRA_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 4, offset: 2 },
    U32Dist::BitsOffset {
        bits: 12,
        offset: 1,
    },
]);

/// Table D.3's default `bit_depth`, and the depth at which the whole
/// `ImageMetadata` bundle collapses to `all_default`.
pub const DEFAULT_BITS_PER_SAMPLE: u32 = 8;

/// Table F.5's `kNoise` bit.
pub const FLAG_NOISE: u64 = 0x01;
/// Table F.5's `kPatches` bit.
pub const FLAG_PATCHES: u64 = 0x02;
/// Table F.5's `kSplines` bit.
pub const FLAG_SPLINES: u64 = 0x10;
/// Table F.5's `kSkipAdaptiveLFSmoothing` bit.
pub const FLAG_SKIP_ADAPTIVE_LF_SMOOTHING: u64 = 0x80;

/// 18181-1 F.6: `U32(0, 1, 2, 3 + u(1))` for `num_ds`.
const NUM_DS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::BitsOffset { bits: 1, offset: 3 },
]);

/// The only `group_size_shift` a kVarDCT frame can have: F.2 does not read the
/// field outside kModular, so `group_dim` is `128 << 1 == 256`.
pub const VARDCT_GROUP_SIZE_SHIFT: u32 = 1;

/// Largest value F.2's `u(3)` `x_qm_scale` / `b_qm_scale` fields can carry.
const MAX_QM_SCALE: u32 = 7;

/// I.5.3's per-channel HF scale exponents, as signalled.
///
/// I.5.3 multiplies the X and B channels by `pow(0.8, x_qm_scale - 2)` and
/// `pow(0.8, b_qm_scale - 2)`. Writing `2` for both makes each factor exactly
/// `1`, so the dequantization matrices of I.2.5 are the only frequency shaping
/// in the frame. That is a *choice*, not a default — Table F.2's default for
/// `x_qm_scale` in a kVarDCT XYB frame is 3 — and it is made because a slice
/// whose job is to prove the pipeline should have one fewer scalar that can be
/// wrong on only one side. Rate/quality tuning of these two fields belongs to
/// the adaptive-quantization slice.
pub const NEUTRAL_QM_SCALE: u32 = 2;

/// Writes the signature, `SizeHeader` and `ImageMetadata` of an XYB-encoded
/// 8-bit sRGB image (18181-1 D.1, D.2, D.3).
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] for a zero or oversized dimension, or a bit
/// writer error.
pub fn write_image_headers(w: &mut BitWriter, width: u32, height: u32) -> Result<()> {
    write_image_headers_with_depth(w, width, height, DEFAULT_BITS_PER_SAMPLE)
}

/// Writes the signature, `SizeHeader` and `ImageMetadata` of an XYB-encoded
/// sRGB image whose *source* samples were `bits_per_sample` deep
/// (18181-1 D.1, D.2, D.3).
///
/// # What the bit depth does and does not mean here
///
/// A kVarDCT frame reconstructs to **float XYB** whatever this field says: the
/// coefficients are quantized in a float space and L.2's inverse opsin
/// transform produces floats. `bit_depth` is what a decoder quantizes those
/// floats to when it is asked for integer samples, so it is the field that
/// decides whether a 16-bit source survives the round trip as 16-bit or is
/// crushed to 8-bit on the way out. It changes no coefficient and no
/// quantization decision inside this encoder — only the declared output
/// precision.
///
/// At [`DEFAULT_BITS_PER_SAMPLE`] this is byte-identical to the two-bit
/// `all_default` form the module documentation describes, because 8-bit
/// integer is exactly Table D.3's default row. Any other depth breaks that
/// row, and Table D.3's `all_default` is all-or-nothing, so the bundle is
/// written out field by field — taking the table's own default for every row
/// that can still keep it, in the Table D.3 order the decoder reads.
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] for a zero or oversized dimension, or a
/// `bits_per_sample` outside `1..=`[`MAX_BITS_PER_SAMPLE`], or a bit writer
/// error.
pub fn write_image_headers_with_depth(
    w: &mut BitWriter,
    width: u32,
    height: u32,
    bits_per_sample: u32,
) -> Result<()> {
    write_image_headers_with_depth_and_buffers(w, width, height, bits_per_sample, true)
}

/// As [`write_image_headers_with_depth`], with explicit control over Table D.3's
/// `modular_16bit_buffers` flag (`false` when extreme high-rate `LfQuant`
/// samples require signed 32-bit Modular buffers under 18181-1 H.1).
///
/// # Errors
///
/// As [`write_image_headers_with_depth`].
pub fn write_image_headers_with_depth_and_buffers(
    w: &mut BitWriter,
    width: u32,
    height: u32,
    bits_per_sample: u32,
    modular_16bit_buffers: bool,
) -> Result<()> {
    write_image_headers_full(
        w,
        width,
        height,
        bits_per_sample,
        modular_16bit_buffers,
        &[],
    )
}

/// Writes signature, `SizeHeader` and `ImageMetadata` for an XYB-encoded VarDCT
/// image with optional §D.3.6 `kAlpha` extra channels.
pub fn write_image_headers_full(
    w: &mut BitWriter,
    width: u32,
    height: u32,
    bits_per_sample: u32,
    modular_16bit_buffers: bool,
    extra_channels: &[crate::vardct::plan::ExtraChannelDecision],
) -> Result<()> {
    write_image_headers_full_with_colour(
        w,
        width,
        height,
        bits_per_sample,
        modular_16bit_buffers,
        extra_channels,
        false,
    )
}

/// Writes signature, `SizeHeader` and `ImageMetadata` for an XYB-encoded VarDCT
/// image with optional §D.3.6 `kAlpha` extra channels and optional `kGrey`
/// colour-space signalling (18181-1 E.2).
pub fn write_image_headers_full_with_colour(
    w: &mut BitWriter,
    width: u32,
    height: u32,
    bits_per_sample: u32,
    modular_16bit_buffers: bool,
    extra_channels: &[crate::vardct::plan::ExtraChannelDecision],
    greyscale: bool,
) -> Result<()> {
    let is_float32_linear = bits_per_sample == FLOAT32_LINEAR_BITS_PER_SAMPLE;
    if !is_float32_linear && (bits_per_sample == 0 || bits_per_sample > crate::MAX_BITS_PER_SAMPLE)
    {
        return Err(EncodeError::ValueOutOfRange {
            what: "bits_per_sample",
            value: i64::from(bits_per_sample),
        });
    }

    w.write_bits(16, SIGNATURE)?;
    write_size_header(w, width, height)?;

    if bits_per_sample == DEFAULT_BITS_PER_SAMPLE
        && modular_16bit_buffers
        && extra_channels.is_empty()
        && !greyscale
    {
        w.write_bool(true); // ImageMetadata all_default — see the module docs
        w.write_bool(true); // default_m, read even under all_default
        return Ok(());
    }

    w.write_bool(false); // all_default
    w.write_bool(false); // extra_fields: no orientation, preview or animation

    if is_float32_linear {
        w.write_bool(true); // float_sample
        w.write_u32(&FLOAT_BPS_SPEC, 32)?;
        w.write_bits(4, 8 - 1)?; // 1 + u(4) -> 8 exponent bits
    } else {
        w.write_bool(false); // float_sample
        w.write_u32(&INT_BPS_SPEC, bits_per_sample)?;
    }

    let ec_fits_16 = extra_channels
        .iter()
        .all(|ec| ec.bits_per_sample <= crate::headers::MAX_16BIT_BUFFER_BPS);
    w.write_bool(modular_16bit_buffers && ec_fits_16);
    let num_extra =
        u32::try_from(extra_channels.len()).map_err(|_| EncodeError::ValueOutOfRange {
            what: "num_extra",
            value: i64::try_from(extra_channels.len()).unwrap_or(i64::MAX),
        })?;
    w.write_u32(&NUM_EXTRA_SPEC, num_extra)?;
    for &ec in extra_channels {
        crate::headers::write_extra_channel_info(
            w,
            crate::headers::ExtraChannelMeta {
                bits_per_sample: ec.bits_per_sample,
                alpha_associated: ec.alpha_associated,
            },
        )?;
    }
    w.write_bool(true); // xyb_encoded: the point of a kVarDCT frame

    if greyscale {
        // Table E.1: kGrey with D65 white point, no primaries, sRGB (or linear) transfer.
        w.write_bool(false); // all_default
        w.write_bool(false); // want_icc
        w.write_u32(&ENUM_SPEC, 1)?; // kGrey
        w.write_u32(&ENUM_SPEC, 1)?; // kD65
        w.write_bool(false); // have_gamma
        w.write_u32(&ENUM_SPEC, if is_float32_linear { 8 } else { 13 })?;
        w.write_u32(&ENUM_SPEC, 1)?; // kRelative
    } else if is_float32_linear {
        w.write_bool(false); // all_default
        w.write_bool(false); // want_icc
        w.write_u32(&ENUM_SPEC, 0)?; // kRGB
        w.write_u32(&ENUM_SPEC, 1)?; // kD65
        w.write_u32(&ENUM_SPEC, 1)?; // kSRGB primaries
        w.write_bool(false); // have_gamma
        w.write_u32(&ENUM_SPEC, 8)?; // TransferFunction::Linear
        w.write_u32(&ENUM_SPEC, 1)?; // kRelative
    } else {
        w.write_bool(true); // ColourEncoding all_default (sRGB)
    }

    w.write_u64(0)?; // extensions (B.3)
    w.write_bool(true); // default_m
    Ok(())
}

/// Writes the `FrameHeader` of the single kVarDCT frame (18181-1 Table F.2).
///
/// The writer must be byte-aligned on entry: F.1 aligns every frame.
///
/// `x_qm_scale` and `b_qm_scale` are I.5.3's per-channel exponents; pass
/// [`NEUTRAL_QM_SCALE`] for both unless the caller has a reason not to.
/// `restoration` is Table J.1; the production default is filters off
/// ([`RestorationDecision::default`]).
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if a `qm_scale` exceeds the `u(3)` field
/// or `epf_iters > 3`.
pub fn write_frame_header(
    w: &mut BitWriter,
    x_qm_scale: u32,
    b_qm_scale: u32,
    restoration: RestorationDecision,
) -> Result<()> {
    write_frame_header_with_flags(w, x_qm_scale, b_qm_scale, restoration, true)
}

/// Writes the `FrameHeader` of a single kVarDCT frame with explicit control over
/// Table F.5's `kSkipAdaptiveLFSmoothing` flag (`true` sets `0x80`, `false`
/// enables I.5.2 adaptive LF smoothing).
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if a `qm_scale` exceeds `7` or
/// `epf_iters > 3`.
/// Full Table F.2 `FrameHeader` parameters for a `kVarDCT` regular frame.
#[derive(Debug, Clone, Copy)]
pub struct VardctFrameHeaderSpec<'a> {
    /// I.5.3 X-channel matrix scale (`0..=7`).
    pub x_qm_scale: u32,
    /// I.5.3 B-channel matrix scale (`0..=7`).
    pub b_qm_scale: u32,
    /// Table J.1 restoration filter parameters.
    pub restoration: RestorationDecision,
    /// Table F.5 bitmask (`FLAG_SKIP_ADAPTIVE_LF_SMOOTHING | FLAG_PATCHES | ...`).
    pub flags: u64,
    /// §K.2 upsampling factor (`1, 2, 4, 8`).
    pub upsampling: u32,
    /// Number of declared extra channels (`ec_upsampling` and `ec_blending_info` count).
    pub num_extra: usize,
    /// §F.6 pass count (`1..=11`).
    pub num_passes: u32,
    /// §F.6 per-pass shifts (`len == num_passes - 1`).
    pub pass_shifts: &'a [u8],
}

pub fn write_frame_header_with_flags(
    w: &mut BitWriter,
    x_qm_scale: u32,
    b_qm_scale: u32,
    restoration: RestorationDecision,
    skip_adaptive_lf_smoothing: bool,
) -> Result<()> {
    let flags = if skip_adaptive_lf_smoothing {
        FLAG_SKIP_ADAPTIVE_LF_SMOOTHING
    } else {
        0
    };
    write_vardct_frame_header(
        w,
        &VardctFrameHeaderSpec {
            x_qm_scale,
            b_qm_scale,
            restoration,
            flags,
            upsampling: 1,
            num_extra: 0,
            num_passes: 1,
            pass_shifts: &[],
        },
    )
}

/// Writes Table F.2 `FrameHeader` for a `kVarDCT` regular frame, including
/// optional Annex K flags, §K.2 upsampling, §F.6 multi-pass progressive shifts,
/// and extra-channel upsampling/blending entries.
pub fn write_vardct_frame_header(
    w: &mut BitWriter,
    spec: &VardctFrameHeaderSpec<'_>,
) -> Result<()> {
    for (what, value) in [
        ("x_qm_scale", spec.x_qm_scale),
        ("b_qm_scale", spec.b_qm_scale),
    ] {
        if value > MAX_QM_SCALE {
            return Err(EncodeError::ValueOutOfRange {
                what,
                value: i64::from(value),
            });
        }
    }
    if spec.restoration.epf_iters > 3 {
        return Err(EncodeError::ValueOutOfRange {
            what: "epf_iters",
            value: i64::from(spec.restoration.epf_iters),
        });
    }
    if !matches!(spec.upsampling, 1 | 2 | 4 | 8) {
        return Err(EncodeError::ValueOutOfRange {
            what: "upsampling",
            value: i64::from(spec.upsampling),
        });
    }
    if spec.num_passes == 0 || spec.num_passes > 11 {
        return Err(EncodeError::ValueOutOfRange {
            what: "num_passes",
            value: i64::from(spec.num_passes),
        });
    }

    w.write_bool(false); // all_default
    w.write_bits(2, 0)?; // frame_type = kRegularFrame (Table F.3)
    w.write_bits(1, 0)?; // encoding = kVarDCT (Table F.4)
    w.write_u64(spec.flags)?; // flags (Table F.5)

    // metadata.xyb_encoded is true, so do_YCbCr and jpeg_upsampling are absent.
    w.write_u32(&UPSAMPLING_SPEC, spec.upsampling)?;
    for _ in 0..spec.num_extra {
        w.write_u32(&UPSAMPLING_SPEC, spec.upsampling)?;
    }

    w.write_bits(3, spec.x_qm_scale)?;
    w.write_bits(3, spec.b_qm_scale)?;

    // Table F.6 `Passes` bundle.
    w.write_u32(&NUM_PASSES_SPEC, spec.num_passes)?;
    if spec.num_passes != 1 {
        w.write_u32(&NUM_DS_SPEC, 0)?; // num_ds = 0 -> downsample/last_pass absent
        for p in 0..(spec.num_passes - 1) as usize {
            let s = spec.pass_shifts.get(p).copied().unwrap_or(2);
            if s > 3 {
                return Err(EncodeError::ValueOutOfRange {
                    what: "pass shift",
                    value: i64::from(s),
                });
            }
            w.write_bits(2, u32::from(s))?;
        }
    }
    w.write_bool(false); // have_crop

    // BlendingInfo (Table F.7): full frame kReplace -> resets_canvas = true.
    w.write_u32(&BLEND_MODE_SPEC, 0)?;
    for _ in 0..spec.num_extra {
        w.write_u32(&BLEND_MODE_SPEC, 0)?;
    }
    w.write_bool(true); // is_last
    w.write_u32(&NAME_LEN_SPEC, 0)?;

    write_restoration_filter(w, spec.restoration)?;
    w.write_u64(0)?; // frame extensions
    Ok(())
}

/// Writes Table J.1 with default weights (no custom gab/epf tables).
fn write_restoration_filter(w: &mut BitWriter, restoration: RestorationDecision) -> Result<()> {
    // Always non-all_default so we can force gab/epf off without taking the
    // Table J.1 defaults (gab=true, epf_iters=2).
    w.write_bool(false); // all_default
    w.write_bool(restoration.gaborish); // gab
    if restoration.gaborish {
        w.write_bool(false); // gab_custom — use Table J.1 defaults
    }
    w.write_bits(2, u32::from(restoration.epf_iters))?;
    if restoration.epf_iters != 0 {
        // kVarDCT: epf_sharp_custom, epf_weight_custom, epf_sigma_custom all false
        // when present (gated on !all_default and epf_iters).
        w.write_bool(false); // epf_sharp_custom
        w.write_bool(false); // epf_weight_custom
        w.write_bool(false); // epf_sigma_custom
        // epf_sigma_for_modular is kModular-only — absent here.
    }
    w.write_u64(0)?; // restoration-filter extensions
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpxl_bitstream::BitReader;
    use jpxl_core::limits::{AllocGuard, Limits};
    use jpxl_decode::frame::{Encoding, FrameType, read_frame_header};
    use jpxl_decode::headers::decode_image_headers;

    /// The whole point of the high-depth header: a 10/12/14/16-bit source is
    /// declared at its own precision, still XYB-encoded sRGB, and the field
    /// count matches so nothing downstream is shifted by a wrong conditional.
    #[test]
    fn a_high_depth_image_header_declares_its_own_precision() {
        for (width, height) in [(1u32, 1u32), (13, 7), (600, 520)] {
            for bits in [10u32, 12, 14, 16] {
                let mut w = BitWriter::new();
                write_image_headers_with_depth(&mut w, width, height, bits).expect("headers");
                let written = w.bit_len();
                w.zero_pad_to_byte();
                let bytes = w.into_bytes();

                let mut r = BitReader::new(&bytes);
                let parsed = decode_image_headers(&mut r, &Limits::default())
                    .unwrap_or_else(|e| panic!("{width}x{height} at {bits} bits: {e}"));
                assert_eq!(
                    r.total_bits_read(),
                    written,
                    "{width}x{height} at {bits} bits: field shift"
                );
                assert_eq!((parsed.width(), parsed.height()), (width, height));
                assert_eq!(parsed.metadata.bit_depth.bits_per_sample(), bits);
                assert!(parsed.metadata.xyb_encoded, "still a kVarDCT XYB frame");
                assert!(!parsed.metadata.colour_encoding.is_grey());
                assert!(parsed.metadata.ec_info.is_empty());
                assert!(parsed.metadata.default_m);
                assert!(parsed.metadata.preview.is_none());
                assert!(parsed.metadata.animation.is_none());
            }
        }
    }

    /// The 8-bit spelling must stay the two-bit `all_default` form: the
    /// depth parameter is an extension, not a rewrite of the shipped header.
    #[test]
    fn eight_bit_still_takes_the_all_default_shape() {
        let mut defaulted = BitWriter::new();
        write_image_headers(&mut defaulted, 64, 64).expect("headers");
        let default_bits = defaulted.bit_len();
        defaulted.zero_pad_to_byte();

        let mut explicit = BitWriter::new();
        write_image_headers_with_depth(&mut explicit, 64, 64, DEFAULT_BITS_PER_SAMPLE)
            .expect("headers");
        let explicit_bits = explicit.bit_len();
        explicit.zero_pad_to_byte();

        assert_eq!(default_bits, explicit_bits);
        assert_eq!(defaulted.into_bytes(), explicit.into_bytes());
    }

    #[test]
    fn an_unrepresentable_bit_depth_is_rejected() {
        let mut w = BitWriter::new();
        assert!(matches!(
            write_image_headers_with_depth(&mut w, 64, 64, 0),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
        assert!(matches!(
            write_image_headers_with_depth(&mut w, 64, 64, 17),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
    }

    #[test]
    fn the_image_headers_are_two_bits_of_metadata_and_decode_as_xyb_srgb() {
        for (width, height) in [(1u32, 1u32), (8, 8), (13, 7), (600, 520)] {
            let mut w = BitWriter::new();
            write_image_headers(&mut w, width, height).expect("headers");
            let written = w.bit_len();
            w.zero_pad_to_byte();
            let bytes = w.into_bytes();

            let mut r = BitReader::new(&bytes);
            let parsed =
                decode_image_headers(&mut r, &Limits::default()).expect("valid image headers");
            assert_eq!(
                r.total_bits_read(),
                written,
                "{width}x{height}: field shift"
            );
            assert_eq!((parsed.width(), parsed.height()), (width, height));
            assert!(parsed.metadata.xyb_encoded);
            assert!(!parsed.metadata.colour_encoding.is_grey());
            assert_eq!(parsed.metadata.bit_depth.bits_per_sample(), 8);
            assert!(parsed.metadata.ec_info.is_empty());
            assert!(parsed.metadata.default_m);
            assert!(parsed.metadata.preview.is_none());
            assert!(parsed.metadata.animation.is_none());
        }
    }

    fn xyb_metadata() -> jpxl_decode::headers::ImageMetadata {
        let mut w = BitWriter::new();
        write_image_headers(&mut w, 64, 64).expect("headers");
        w.zero_pad_to_byte();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        decode_image_headers(&mut r, &Limits::default())
            .expect("valid")
            .metadata
    }

    #[test]
    fn the_frame_header_round_trips_as_kvardct_with_smoothing_and_filters_off() {
        let metadata = xyb_metadata();
        let mut w = BitWriter::new();
        write_frame_header(
            &mut w,
            NEUTRAL_QM_SCALE,
            NEUTRAL_QM_SCALE,
            RestorationDecision::default(),
        )
        .expect("header");
        let written = w.bit_len();
        w.zero_pad_to_byte();
        let bytes = w.into_bytes();

        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut r = BitReader::new(&bytes);
        let header =
            read_frame_header(&mut r, &metadata, 600, 520, &limits, &mut guard).expect("valid");

        assert_eq!(r.total_bits_read(), written, "no field shifted");
        assert_eq!(header.frame_type, FrameType::RegularFrame);
        assert_eq!(header.encoding, Encoding::VarDct);
        assert!(header.is_last);
        assert!(!header.have_crop);
        assert_eq!(header.upsampling, 1);
        assert_eq!(header.passes.num_passes, 1);
        assert_eq!(header.x_qm_scale, NEUTRAL_QM_SCALE);
        assert_eq!(header.b_qm_scale, NEUTRAL_QM_SCALE);
        assert!(
            !header.flags.adaptive_lf_smoothing(),
            "I.5.2 smoothing must be declined, or LF quantization has no exact inverse"
        );
        assert!(!header.flags.patches());
        assert!(!header.flags.noise());
        assert!(!header.flags.use_lf_frame());
        assert!(!header.restoration_filter.gab);
        assert!(!header.restoration_filter.epf_enabled());
        // F.2 does not read group_size_shift outside kModular.
        assert_eq!(header.group_size_shift, VARDCT_GROUP_SIZE_SHIFT);
        assert_eq!(header.group_dim().expect("valid").get(), 256);
    }

    #[test]
    fn frame_header_with_default_gab_and_epf_parses() {
        let metadata = xyb_metadata();
        let mut w = BitWriter::new();
        write_frame_header(
            &mut w,
            NEUTRAL_QM_SCALE,
            NEUTRAL_QM_SCALE,
            RestorationDecision {
                gaborish: true,
                epf_iters: 2,
            },
        )
        .expect("header");
        w.zero_pad_to_byte();
        let bytes = w.into_bytes();
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut r = BitReader::new(&bytes);
        let header =
            read_frame_header(&mut r, &metadata, 64, 64, &limits, &mut guard).expect("valid");
        assert!(header.restoration_filter.gab);
        assert_eq!(header.restoration_filter.epf.iters, 2);
        assert!(!header.restoration_filter.gab_custom);
    }

    #[test]
    fn an_unrepresentable_qm_scale_is_rejected() {
        let mut w = BitWriter::new();
        assert!(matches!(
            write_frame_header(&mut w, 8, 2, RestorationDecision::default()),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
        assert!(matches!(
            write_frame_header(&mut w, 2, 8, RestorationDecision::default()),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
    }
}
