//! End-to-end decoding of a JPEG XL codestream (18181-1 Annexes A, F, G, H).
//!
//! ```text
//! Table A.1 — codestream
//!                                              Headers          Annexes D, E
//!   headers.metadata.have_preview              Frame preview
//!                                              Frame frames[0]  Annex F
//!   for (i = 1; !frames[i-1].is_last; ++i)     Frame frames[i]
//! ```
//!
//! Each frame is `ZeroPadToByte()`-aligned and then reads as Table F.1:
//! `FrameHeader`, `TOC`, then the sections `LfGlobal`, `LfGroup[...]`,
//! `HfGlobal`, `PassGroup[...]`.
//!
//! # Scope
//!
//! Modular mode only. A `kVarDCT` frame returns
//! [`DecodeError::Unsupported`] naming Annex I, as do the frame features that
//! belong to later slices (splines, noise, YCbCr, chroma subsampling,
//! animation). Nothing here guesses: an unimplemented construct is
//! always a typed error, never wrong pixels.
//!
//! # The modular group pipeline (Annex G)
//!
//! Annex G splits one logical modular image across many sections, and the key
//! to reading it is that there is only **one** channel list for the whole
//! frame:
//!
//! 1. `LfGlobal` (G.1.3) reads the optional global MA tree, then a modular
//!    sub-bitstream over the full channel list — but it decodes only the
//!    meta-channels and any channel small enough to fit in a group, and it
//!    applies **no** inverse transforms ([`ChannelStop::GlobalModular`]).
//! 2. Each `LfGroup` (G.2.3) decodes the channels whose `hshift` *and*
//!    `vshift` are at least 3, over the LF-group rectangle, and copies them in.
//! 3. Each `PassGroup` (G.4.2) decodes the channels whose
//!    `minshift <= min(hshift, vshift) < maxshift`, over the group rectangle,
//!    and copies them in.
//! 4. Only when every group is decoded do the inverse transforms of H.6 run,
//!    over the now-complete image.
//!
//! Steps 2 and 3 only have work to do when a transform has produced shifted
//! channels — in practice Squeeze. For an image with no squeeze and no channel
//! larger than `group_dim`, step 1 decodes everything.

use jpxl_bitstream::BitReader;
use jpxl_core::color::OpsinInverse;
use jpxl_core::limits::{AllocGuard, Limits};

use crate::container;
use crate::error::{DecodeError, Result};
use crate::frame::blending::ALPHA_SELF_RULE_IS_THE_NAMED_CHANNEL;
use crate::frame::{
    BlendContext, BlendMode, BlendingInfo, Canvas, Encoding, FrameGeometry, FrameHeader, FrameType,
    PlaneDims, Rect, Toc, UpsamplingWeightSet, read_frame_header, read_toc,
    stream_index as stream_index_of,
};
use crate::headers::{ImageHeaders, ImageMetadata, Orientation, decode_image_headers_metered};
use crate::modular::{
    Channel, ChannelSpec, ChannelStop, GlobalTree, ModularImage, ModularOptions, TreeSource,
    decode_sub_bitstream_partial, decode_sub_bitstream_with, read_global_tree,
};

/// One decoded channel of the output image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Bits per sample, from `metadata.bit_depth` or `ec_info[i].bit_depth`
    /// (18181-1 G.4.2, last paragraph).
    pub bits_per_sample: u32,
    /// Samples in raster order.
    pub samples: Vec<i32>,
}

impl Plane {
    /// The sample at `(x, y)`, or 0 out of bounds.
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> i32 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        self.samples
            .get(y as usize * self.width as usize + x as usize)
            .copied()
            .unwrap_or(0)
    }

    /// The largest legal sample value, `(1 << bits_per_sample) - 1`.
    #[must_use]
    pub const fn max_value(&self) -> u32 {
        if self.bits_per_sample >= 32 {
            u32::MAX
        } else {
            (1u32 << self.bits_per_sample) - 1
        }
    }
}

/// One decoded colour channel as `f32` samples.
///
/// This is the representation 18181-3 §4.2 grades against: nominal `[0, 1]`,
/// **not clipped**, one value per sample per channel. A `kVarDCT` frame
/// produces these directly (XYB is a float space and quantizing at assembly
/// would throw away exactly the precision the conformance thresholds measure);
/// a modular frame does not have them at all.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatPlane {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Samples in raster order, in the signalled colour encoding.
    pub samples: Vec<f32>,
}

impl FloatPlane {
    /// The sample at `(x, y)`, or `0.0` out of bounds.
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        self.samples
            .get(y as usize * self.width as usize + x as usize)
            .copied()
            .unwrap_or(0.0)
    }
}

/// A fully decoded image.
///
/// # Integer and float representations
///
/// [`planes`](DecodedImage::planes) is always populated and is what the
/// PGM/PPM writer consumes. [`float_planes`](DecodedImage::float_planes) is
/// populated only by the `kVarDCT` path, and where it is present it is the
/// **authoritative** result: the integer planes are its quantization to
/// `bits_per_sample`, done once here so that every existing consumer keeps
/// working unchanged. Lossless modular decoding stays exactly integer and
/// gains nothing from a float copy, so it does not get one.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedImage {
    /// Image width in samples.
    pub width: u32,
    /// Image height in samples.
    pub height: u32,
    /// Colour channels first (1 for greyscale, 3 otherwise), then the extra
    /// channels in index order — the G.1.3 channel order.
    pub planes: Vec<Plane>,
    /// How many leading planes are colour rather than extra channels.
    pub num_colour_channels: usize,
    /// The embedded ICC profile, present exactly when
    /// `metadata.colour_encoding.want_icc` was set (Table A.1, E.4).
    ///
    /// These are the profile's own bytes, byte-identical to what the encoder
    /// was given. Interpreting them is out of scope for a codestream decoder.
    pub icc_profile: Option<Vec<u8>>,
    /// The colour channels as unclipped `f32`, for a frame that decoded to a
    /// float space (`kVarDCT`). `None` for modular frames. See the type
    /// documentation.
    pub float_planes: Option<Vec<FloatPlane>>,
    /// Signalled colour encoding from `ImageMetadata` (18181-1 Annex E.2).
    pub colour_encoding: crate::headers::colour::ColourEncoding,
    /// Signalled HDR tone-mapping metadata from `ImageMetadata` (18181-1 Annex E.3).
    pub tone_mapping: crate::headers::colour::ToneMapping,
}

impl DecodedImage {
    /// Signalled colour encoding from `ImageMetadata` (18181-1 Annex E.2).
    #[must_use]
    pub const fn colour_encoding(&self) -> &crate::headers::colour::ColourEncoding {
        &self.colour_encoding
    }

    /// Signalled HDR tone-mapping metadata from `ImageMetadata` (18181-1 Annex E.3).
    #[must_use]
    pub const fn tone_mapping(&self) -> &crate::headers::colour::ToneMapping {
        &self.tone_mapping
    }

    /// Opt-in HDR-to-display tone mapping onto an sRGB display.
    ///
    /// Converts the decoded colour channels from `self.colour_encoding` (`KPq`,
    /// `KHlg`, `KLinear`, `KSrgb`, `K709`, or `Gamma`) into display-referred
    /// linear light (`1.0 = tone_mapping.intensity_target` nits), converts wide
    /// primaries (`K2100` / `KP3`) to linear sRGB, runs
    /// [`jpxl_core::tone_map::tone_map_linear_rgb_planes`], encodes to sRGB via
    /// [`jpxl_core::color::linear_to_srgb_slice`], and re-quantizes the integer
    /// colour planes at `self.colour_bits_per_sample().clamp(8, 16)`.
    ///
    /// Any extra channels (such as alpha) are preserved untouched. Default
    /// [`decode`] / [`decode_frames`] outputs remain untouched (as-stored) for
    /// Part 3 conformance.
    ///
    /// # Errors
    ///
    /// * [`DecodeError::Unsupported`] if the image uses an embedded ICC profile
    ///   (`want_icc`), a non-D65 white point, custom primaries, or an
    ///   unsupported transfer function (`KDci` / `KUnknown`).
    /// * [`DecodeError::FieldOutOfRange`] if the colour plane count or lengths
    ///   are inconsistent with `num_colour_channels`.
    pub fn tone_map_to_srgb(
        &self,
        options: jpxl_core::tone_map::DisplayToneMapOptions,
    ) -> Result<Self> {
        use crate::headers::colour::{ColourEncoding, CustomTransferFunction, ToneMapping};
        use crate::headers::enums::{ColourSpace, Primaries, TransferFunction, WhitePoint};
        use jpxl_core::color::{
            BT2020_TO_SRGB, P3_TO_SRGB, PQ_MAX_NITS, apply_3x3_matrix_planes, hlg_inverse_oetf,
            hlg_ootf_rgb, linear_to_srgb_slice, pq_eotf, srgb_to_linear,
        };
        use jpxl_core::tone_map::{
            DisplayToneMapOptions, ToneMapParams, tone_map_linear_rgb_planes,
        };

        let ce = &self.colour_encoding;
        if ce.want_icc {
            return Err(unsupported(
                "tone mapping an ICC-profiled colour encoding",
                "18181-1 E.4",
            ));
        }
        if ce.white_point != WhitePoint::KD65 {
            return Err(unsupported(
                "tone mapping a non-D65 white point",
                "18181-1 E.2",
            ));
        }
        let num_colour = self.num_colour_channels;
        if num_colour != 1 && num_colour != 3 {
            return Err(DecodeError::out_of_range(
                "num_colour_channels",
                "E.2",
                num_colour as u64,
            ));
        }
        let is_grey = num_colour == 1;

        let extract_colour_plane = |idx: usize| -> Result<Vec<f32>> {
            if let Some(fp) = self.float_planes.as_ref().and_then(|v| v.get(idx)) {
                return Ok(fp.samples.clone());
            }
            let plane = self.planes.get(idx).ok_or_else(|| {
                DecodeError::out_of_range("colour plane index", "E.2", idx as u64)
            })?;
            let max = plane.max_value() as f32;
            if max <= 0.0 {
                return Ok(vec![0.0; plane.samples.len()]);
            }
            let inv_max = 1.0 / max;
            Ok(plane.samples.iter().map(|&v| v as f32 * inv_max).collect())
        };

        let mut rgb: [Vec<f32>; 3] = if is_grey {
            let y = extract_colour_plane(0)?;
            [y.clone(), y.clone(), y]
        } else {
            [
                extract_colour_plane(0)?,
                extract_colour_plane(1)?,
                extract_colour_plane(2)?,
            ]
        };

        let intensity_target = sanitized_intensity_target(self.tone_mapping.intensity_target);

        // 1. Decode signalled transfer function to display-referred linear light
        //    in the source primaries (`1.0 = intensity_target` nits).
        match ce.tf {
            CustomTransferFunction::Enumerated(TransferFunction::KLinear) => {}
            CustomTransferFunction::Enumerated(TransferFunction::KSrgb) => {
                for plane in &mut rgb {
                    for v in plane.iter_mut() {
                        *v = srgb_to_linear(*v);
                    }
                }
            }
            CustomTransferFunction::Enumerated(TransferFunction::K709) => {
                for plane in &mut rgb {
                    for v in plane.iter_mut() {
                        *v = rec709_to_linear(*v);
                    }
                }
            }
            CustomTransferFunction::Enumerated(TransferFunction::KPq) => {
                let scale = PQ_MAX_NITS / intensity_target;
                for plane in &mut rgb {
                    for v in plane.iter_mut() {
                        *v = pq_eotf(*v) * scale;
                    }
                }
            }
            CustomTransferFunction::Enumerated(TransferFunction::KHlg) => {
                let [r, g, b] = &mut rgb;
                for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
                    let rs = hlg_inverse_oetf(*rp);
                    let gs = hlg_inverse_oetf(*gp);
                    let bs = hlg_inverse_oetf(*bp);
                    let [rd, gd, bd] = hlg_ootf_rgb(rs, gs, bs, intensity_target);
                    *rp = rd;
                    *gp = gd;
                    *bp = bd;
                }
            }
            CustomTransferFunction::Gamma(gamma) => {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "intentional one-time narrowing of bounded gamma exponent"
                )]
                let exponent = (f64::from(gamma) / 1e7) as f32;
                let inv_exp = if exponent > 0.0 { 1.0 / exponent } else { 0.0 };
                for plane in &mut rgb {
                    for v in plane.iter_mut() {
                        if inv_exp == 0.0 {
                            *v = 0.0;
                        } else {
                            let d = v.abs().powf(inv_exp);
                            *v = if *v < 0.0 { -d } else { d };
                        }
                    }
                }
            }
            _ => {
                return Err(unsupported(
                    "tone mapping a transfer function other than sRGB, BT.709, linear, PQ, HLG or gamma",
                    "18181-1 E.6",
                ));
            }
        }

        // 2. Convert wide primaries to display-referred linear sRGB before tone
        //    mapping so luminance weights and soft gamut compression operate in
        //    the target sRGB gamut.
        if !is_grey {
            let [r, g, b] = &mut rgb;
            match ce.primaries {
                Primaries::KSrgb => {}
                Primaries::K2100 => apply_3x3_matrix_planes(&BT2020_TO_SRGB, r, g, b),
                Primaries::KP3 => apply_3x3_matrix_planes(&P3_TO_SRGB, r, g, b),
                _ => {
                    return Err(unsupported(
                        "tone mapping primaries other than sRGB, BT.2100, or P3",
                        "18181-1 E.5",
                    ));
                }
            }
        }

        // 3. Tone-map linear sRGB onto the target display luminance.
        let src_params = ToneMapParams {
            intensity_target,
            min_nits: self.tone_mapping.min_nits,
            relative_to_max_display: self.tone_mapping.relative_to_max_display,
            linear_below: self.tone_mapping.linear_below,
        };
        {
            let [r, g, b] = &mut rgb;
            let len = r.len().min(g.len()).min(b.len());
            let workers = crate::parallel::worker_count(
                len.saturating_mul(3),
                crate::parallel::MIN_MAP_SAMPLES_PER_WORKER,
            );
            let sample_bands = crate::parallel::bands(len, workers);
            let band_len = sample_bands.first().map_or(0, |band| band.len());
            if sample_bands.len() <= 1 || band_len == 0 {
                tone_map_linear_rgb_planes(r, g, b, src_params, options);
            } else {
                std::thread::scope(|scope| {
                    for ((rb, gb), bb) in r
                        .chunks_mut(band_len)
                        .zip(g.chunks_mut(band_len))
                        .zip(b.chunks_mut(band_len))
                    {
                        scope.spawn(move || {
                            tone_map_linear_rgb_planes(rb, gb, bb, src_params, options);
                        });
                    }
                });
            }
        }

        // 4. Encode display-referred linear sRGB to sRGB OETF and re-quantize.
        let out_bits = self.colour_bits_per_sample().clamp(8, 16);
        let out_max = ((1u32 << out_bits) - 1) as f32;
        let extra_count = self.planes.len().saturating_sub(num_colour);
        let mut out_planes = Vec::with_capacity(num_colour + extra_count);
        let mut out_floats = Vec::with_capacity(num_colour + extra_count);

        for mut samples in rgb.into_iter().take(num_colour) {
            linear_to_srgb_slice(&mut samples);
            let quantized = quantize_plane_banded(&samples, out_max);
            out_planes.push(Plane {
                width: self.width,
                height: self.height,
                bits_per_sample: out_bits,
                samples: quantized,
            });
            out_floats.push(FloatPlane {
                width: self.width,
                height: self.height,
                samples,
            });
        }

        // 5. Preserve extra / alpha channels untouched.
        for (offset, plane) in self.planes.iter().skip(num_colour).enumerate() {
            out_planes.push(plane.clone());
            if let Some(fp) = self
                .float_planes
                .as_ref()
                .and_then(|v| v.get(num_colour + offset))
            {
                out_floats.push(fp.clone());
            } else {
                let max = plane.max_value() as f32;
                let inv_max = if max > 0.0 { 1.0 / max } else { 0.0 };
                out_floats.push(FloatPlane {
                    width: plane.width,
                    height: plane.height,
                    samples: plane.samples.iter().map(|&v| v as f32 * inv_max).collect(),
                });
            }
        }

        let display_nits = if options.display_nits.is_finite() && options.display_nits > 0.0 {
            options.display_nits
        } else {
            DisplayToneMapOptions::default().display_nits
        };

        Ok(Self {
            width: self.width,
            height: self.height,
            planes: out_planes,
            num_colour_channels: num_colour,
            icc_profile: None,
            float_planes: Some(out_floats),
            colour_encoding: ColourEncoding {
                all_default: !is_grey,
                want_icc: false,
                colour_space: if is_grey {
                    ColourSpace::KGrey
                } else {
                    ColourSpace::KRgb
                },
                white_point: WhitePoint::KD65,
                white: None,
                primaries: Primaries::KSrgb,
                red: None,
                green: None,
                blue: None,
                tf: CustomTransferFunction::Enumerated(TransferFunction::KSrgb),
                rendering_intent: ce.rendering_intent,
            },
            tone_mapping: ToneMapping {
                intensity_target: display_nits,
                min_nits: 0.0,
                relative_to_max_display: false,
                linear_below: 0.0,
            },
        })
    }

    /// Interleaves the colour channels into one `u16` buffer, clamping each
    /// sample to its plane's range.
    ///
    /// This is what a PGM/PPM writer wants. Extra channels are not included:
    /// compositing alpha is Annex L's job, not this function's.
    #[must_use]
    pub fn interleaved_colour(&self) -> Vec<u16> {
        let n = self.num_colour_channels;
        let mut out = Vec::with_capacity(self.width as usize * self.height as usize * n);
        for y in 0..self.height {
            for x in 0..self.width {
                for plane in self.planes.iter().take(n) {
                    let max = i64::from(plane.max_value());
                    let v = i64::from(plane.get(x, y)).clamp(0, max);
                    out.push(u16::try_from(v).unwrap_or(u16::MAX));
                }
            }
        }
        out
    }

    /// Bits per sample of the colour channels.
    #[must_use]
    pub fn colour_bits_per_sample(&self) -> u32 {
        self.planes.first().map_or(8, |p| p.bits_per_sample)
    }
}

/// Number of reference slots F.2's `save_as_reference` can name.
///
/// The field is a `u(2)`, so four; slot 0 is a real slot, not "none" (F.2
/// distinguishes "not saved" by `can_reference` being false, not by the
/// index).
pub const NUM_REFERENCE_SLOTS: usize = 4;

/// **Flip point — what `Reference[ref]`'s coordinates mean (K.3.1).**
///
/// K.3.1 says a patch sample is "the sample from channel c at the position
/// `(x0 + x, y0 + y)` in `Reference[ref]`". A reference frame may carry a crop
/// (F.2), so its own rectangle need not start at the canvas origin, and the
/// clause never says which of the two `Reference[ref]` is.
///
/// `true` (shipped): `Reference[ref]` is canvas-sized, so `(x0 + x, y0 + y)`
/// is a canvas coordinate and a cropped reference contributes only its own
/// rectangle, zero elsewhere. This is the reading that makes "Reference" mean
/// the same thing here as it does for frame blending (F.2), where a reference
/// is unambiguously something composited onto the canvas.
///
/// `false`: coordinates are relative to the reference frame's own crop origin.
///
/// **Unexercised.** Every reference frame available has crop origin `(0, 0)`,
/// where the two readings coincide exactly. `bike`/`bike_5`/`progressive` all
/// carry a 22x20 or 29x28 reference at `(0, 0)`.
pub const PATCH_REFERENCE_IS_CANVAS_COORDINATES: bool = true;

/// A stored reference frame (F.2 `save_as_reference`), as K.3 reads it.
///
/// Held in the colour space *before* the inverse colour transform — XYB for an
/// `xyb_encoded` image — because that is where K.3.2 blends: "the sample
/// values `new_sample` are in the colour space before the inverse colour
/// transforms from L.2, L.3 and L.4 are applied". Storing display-space RGB
/// here and converting back would be lossy and, for the `kModular` reference
/// frames real encoders emit, circular.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceFrame {
    /// Canvas x of the stored rectangle's left edge (F.2 `x0`).
    pub origin_x: i32,
    /// Canvas y of the stored rectangle's top edge (F.2 `y0`).
    pub origin_y: i32,
    /// Rectangle width in samples.
    pub width: u32,
    /// Rectangle height in samples.
    pub height: u32,
    /// The three colour planes, raster order, `width * height` each.
    pub planes: [Vec<f32>; 3],
    /// The extra channels, in `ec_info` index order, on G.4.2's `[0, 1]`
    /// scale. K.3.2 blends these alongside the colour planes, and an
    /// alpha-using mode reads its alpha from one of them.
    pub extra: Vec<Vec<f32>>,
}

impl ReferenceFrame {
    /// The sample at a **canvas** coordinate, or `0.0` outside the stored
    /// rectangle.
    ///
    /// See [`PATCH_REFERENCE_IS_CANVAS_COORDINATES`] for why the argument is a
    /// canvas coordinate rather than a rectangle-relative one.
    #[must_use]
    pub fn get(&self, channel: usize, x: u32, y: u32) -> f32 {
        self.sample(self.planes.get(channel), x, y)
    }

    /// The extra-channel sample at a **canvas** coordinate, or `0.0` outside
    /// the stored rectangle or past the last extra channel.
    #[must_use]
    pub fn get_extra(&self, channel: usize, x: u32, y: u32) -> f32 {
        self.sample(self.extra.get(channel), x, y)
    }

    fn sample(&self, plane: Option<&Vec<f32>>, x: u32, y: u32) -> f32 {
        let (ox, oy) = if PATCH_REFERENCE_IS_CANVAS_COORDINATES {
            (self.origin_x, self.origin_y)
        } else {
            (0, 0)
        };
        let Some(lx) = i64::from(x).checked_sub(i64::from(ox)) else {
            return 0.0;
        };
        let Some(ly) = i64::from(y).checked_sub(i64::from(oy)) else {
            return 0.0;
        };
        if lx < 0 || ly < 0 || lx >= i64::from(self.width) || ly >= i64::from(self.height) {
            return 0.0;
        }
        // Both are in `0..width`/`0..height` after the range test above, so
        // the conversions cannot fail on any target.
        let (lx, ly) = (
            usize::try_from(lx).unwrap_or(0),
            usize::try_from(ly).unwrap_or(0),
        );
        let idx = ly * self.width as usize + lx;
        plane.and_then(|p| p.get(idx)).copied().unwrap_or(0.0)
    }
}

/// The four `save_as_reference` slots of F.2.
type ReferenceSlots = [Option<ReferenceFrame>; NUM_REFERENCE_SLOTS];

/// Number of `LFFrame[]` slots F.2 can address.
///
/// `lf_level` is `1 + u(2)`, so a `kLFFrame` writes `LFFrame[lf_level - 1]`
/// with the index in `0..4`, and G.2.2 reads `LFFrame[lf_level]` with
/// `lf_level` the *consuming* frame's own field — 0 for a regular frame.
pub const NUM_LF_FRAME_SLOTS: usize = 4;

/// **Flip point — what an `LFFrame[]` slot holds (F.2 + G.2.2 + L.2.2).**
///
/// F.2 records "the samples of the frame before any colour transform is
/// applied" as `LFFrame[lf_level - 1]`, and G.2.2 says those samples are used
/// *instead of* what G.2.2 and I.5.2 would have produced — i.e. instead of
/// **dequantized** LF. The two sentences pull in different directions for a
/// `kModular` LF frame, whose decoded samples are integers:
///
/// * `true` (shipped): L.2.2's `kModular` pre-step (`X = x' *
///   m_x_lf_unscaled`, `Y = y' * m_y_lf_unscaled`, `B = (B' + Y') *
///   m_b_lf_unscaled`) is applied before storing, so the slot holds float XYB
///   in exactly the space I.5.2 outputs. This is the only reading that can
///   satisfy G.2.2 at all: a `kModular` frame's `LfGlobal` carries
///   `LfChannelDequantization` but **not** the `Quantizer` bundle, so
///   `mXDC = (1 << 16) * m_x_lf_unscaled / (global_scale * quant_lf)` is not
///   computable for it, and the raw integers are in no shared scale.
/// * `false`: the slot holds the raw modular integers and something later
///   scales them. Nothing in G.2.2 says what.
///
/// Same reading, and the same clause, as [`reference_from_modular`] applies
/// for `save_before_ct` reference frames. Probed end to end: see
/// `docs/experiments/2026-08-04-lf-frame-and-multipass.md`.
pub const LF_FRAME_IS_XYB_PRESTEP: bool = true;

/// **Flip point — G.4.2's "the channel dimensions exceed group_dim".**
///
/// G.1.3 stops the `GlobalModular` decode at the first channel that is not
/// "at most `group_dim`" in both dimensions; G.4.2 then admits a channel to
/// group decoding only if "the channel dimensions exceed `group_dim` x
/// `group_dim`". Taken together with unshifted dimensions those two tests
/// leave a hole: a Squeeze pyramid's channel list is **not** monotone in size,
/// so a small channel sitting *after* a large one is decoded by neither rule
/// and stays zero. `progressive`'s LF frame is exactly that shape — its
/// channels 37/38 are 127x169 with `(hshift, vshift) = (2, 1)`, sitting after
/// a 254x338 channel.
///
/// * `true` (shipped): the comparison is against the channel's *own* grid,
///   `group_dim >> hshift` by `group_dim >> vshift` — the same right shift
///   G.2.3 and G.4.2 apply to the group rectangle two sentences later. Every
///   channel after G.1.3's stop then exceeds its shifted group, so the hole
///   closes and "remaining channel" means what the NOTE at G.1.3 says it
///   means.
/// * `false`: the literal unshifted comparison.
///
/// The two readings agree on every channel whose shifts are zero, which is
/// every non-Squeeze stream — all of slices 5-9's modular fixtures. They
/// disagree only on a squeezed channel list, and there `false` desynchronises
/// the very first pass-group section. Settled by the section-exhaustion gate:
/// see `docs/experiments/2026-08-04-lf-frame-and-multipass.md`.
pub const G42_SIZE_TEST_IS_SHIFTED: bool = true;

/// A stored `kLFFrame` (F.2), in the space G.2.2 substitutes for I.5.2's
/// output.
///
/// One sample per 8x8 block of the consuming frame: a `kLFFrame` with
/// `lf_level = 1` has frame dimensions `ceil(width / 8) x ceil(height / 8)`
/// (F.1), which is exactly the LF grid.
#[derive(Debug, Clone, PartialEq)]
pub struct LfFrame {
    /// Width in LF samples.
    pub width: u32,
    /// Height in LF samples.
    pub height: u32,
    /// The three planes in Table I.1's `X, Y, B` numbering, raster order.
    pub planes: [Vec<f32>; 3],
}

/// The `LFFrame[]` slots of F.2.
type LfFrameSlots = [Option<LfFrame>; NUM_LF_FRAME_SLOTS];

/// K.5.2's noise seed inputs for one frame: `vis_frame_idx` and
/// `invis_frame_idx`, computed by the frame loop (see its definition) and
/// threaded down to [`crate::frame::noise::synthesize_noise_channels`]'s
/// `seed0`.
#[derive(Debug, Clone, Copy)]
struct NoiseFrameSeed {
    vis_frame_idx: u64,
    invis_frame_idx: u64,
}

impl NoiseFrameSeed {
    /// `seed0 = (vis_frame_idx << 32) + invis_frame_idx` (K.5.2).
    const fn seed0(self) -> u64 {
        (self.vis_frame_idx << 32) + self.invis_frame_idx
    }
}

/// Presentation duration of a decoded frame (18181-1 F.2, Table F.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameDuration {
    /// Duration in animation ticks (`0` for a non-animated still or a final
    /// zero-duration frame).
    Ticks(u32),
    /// The `0xFFFF_FFFF` (`DURATION_NEXT_PAGE`) sentinel meaning "present until
    /// the viewer advances to the next page".
    NextPage,
}

impl FrameDuration {
    /// Converts a raw F.2 `duration` field into a typed [`FrameDuration`].
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        if raw == crate::frame::header::DURATION_NEXT_PAGE {
            Self::NextPage
        } else {
            Self::Ticks(raw)
        }
    }

    /// Converts a tick duration into [`std::time::Duration`] against an
    /// [`AnimationHeader`](crate::headers::animation::AnimationHeader) using
    /// checked `u128` rational arithmetic (`ticks * tps_denominator / tps_numerator`).
    ///
    /// Returns `None` for [`Self::NextPage`] or if `tps_numerator == 0` or the
    /// result overflows `u64` seconds.
    #[must_use]
    pub fn as_std_duration(
        self,
        animation: &crate::headers::animation::AnimationHeader,
    ) -> Option<std::time::Duration> {
        let Self::Ticks(ticks) = self else {
            return None;
        };
        if animation.tps_numerator == 0 {
            return None;
        }
        let num = u128::from(ticks).checked_mul(u128::from(animation.tps_denominator))?;
        let den = u128::from(animation.tps_numerator);
        let secs = u64::try_from(num / den).ok()?;
        let rem = num % den;
        let nanos_u128 = rem.checked_mul(1_000_000_000)? / den;
        let nanos = u32::try_from(nanos_u128).ok()?;
        Some(std::time::Duration::new(secs, nanos))
    }
}

/// One presented frame yielded by [`FrameDecoder`] or [`decode_frames`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedFrame {
    /// Fully composited, oriented image with ICC profile attached.
    pub image: DecodedImage,
    /// Presentation duration from the frame header.
    pub duration: FrameDuration,
    /// Packed SMPTE timecode when `animation.have_timecodes` is set.
    pub timecode: Option<u32>,
    /// Raw frame name bytes (UTF-8 per 18181-1 F.2).
    pub name: Vec<u8>,
}

/// All presented frames of a codestream, returned by [`decode_frames`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedSequence {
    /// Animation timing header, if `metadata.have_animation` was set.
    pub animation: Option<crate::headers::animation::AnimationHeader>,
    /// Presented frames in display order.
    pub frames: Vec<DecodedFrame>,
}

/// Streaming decoder yielding presented frames one at a time without retaining
/// earlier outputs.
pub struct FrameDecoder<'a> {
    codestream: std::borrow::Cow<'a, [u8]>,
    headers: ImageHeaders,
    icc_profile: Option<Vec<u8>>,
    limits: Limits,
    guard: AllocGuard,
    cursor: usize,
    done: bool,
    total_frames: u32,
    regular_frames: u32,
    presented_frames: u32,
    presented_pixels: u64,
    vis_frame_idx: u64,
    invis_frame_idx: u64,
    canvas: Option<Canvas>,
    references: ReferenceSlots,
    canvases: CanvasSlots,
    lf_frames: LfFrameSlots,
}

impl<'a> FrameDecoder<'a> {
    /// Opens a naked codestream or Part 2 container for streaming frame decode.
    ///
    /// Parses image headers and ICC profile, and transparently skips any
    /// embedded preview frame (validating its header, TOC, and bounds without
    /// decoding preview pixels) so the main sequence starts with fresh state.
    pub fn new(data: &'a [u8], limits: &Limits) -> Result<Self> {
        let mut guard = AllocGuard::new(limits);
        let codestream: std::borrow::Cow<'a, [u8]> = if container::is_container(data) {
            std::borrow::Cow::Owned(container::extract_codestream(data, &mut guard)?)
        } else {
            std::borrow::Cow::Borrowed(data)
        };

        let mut reader = BitReader::new(codestream.as_ref());
        let headers = decode_image_headers_metered(&mut reader, limits, &mut guard)?;

        let icc_profile = if headers.metadata.colour_encoding.want_icc {
            Some(crate::icc::read_icc_profile(&mut reader, &mut guard)?)
        } else {
            None
        };

        reader.zero_pad_to_byte()?;
        let mut cursor = usize::try_from(reader.total_bits_read() / 8).map_err(|_| {
            unsupported("a codestream larger than the address space", "18181-1 A.1")
        })?;

        skip_preview_frame(
            codestream.as_ref(),
            &mut cursor,
            &headers,
            limits,
            &mut guard,
        )?;

        Ok(Self {
            codestream,
            headers,
            icc_profile,
            limits: *limits,
            guard,
            cursor,
            done: false,
            total_frames: 0,
            regular_frames: 0,
            presented_frames: 0,
            presented_pixels: 0,
            vis_frame_idx: 0,
            invis_frame_idx: 0,
            canvas: None,
            references: [None, None, None, None],
            canvases: [None, None, None, None],
            lf_frames: [None, None, None, None],
        })
    }

    /// Animation metadata, if the codestream carries an `AnimationHeader`.
    #[must_use]
    pub const fn animation(&self) -> Option<&crate::headers::animation::AnimationHeader> {
        self.headers.metadata.animation.as_ref()
    }

    /// Parsed image headers.
    #[must_use]
    pub const fn headers(&self) -> &ImageHeaders {
        &self.headers
    }

    /// Whether the final frame (`is_last == true`) has been consumed.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.done
    }

    /// Decodes and returns the next presented frame, or `Ok(None)` once the
    /// codestream has ended.
    ///
    /// Invisible frames (`kLFFrame`, `kReferenceOnly`, and zero-duration
    /// non-final normal compositing layers) are processed internally without
    /// being yielded.
    pub fn next_frame(&mut self) -> Result<Option<DecodedFrame>> {
        if self.done {
            return Ok(None);
        }
        let codestream = self.codestream.as_ref();
        let limits = &self.limits;
        loop {
            self.total_frames = self.total_frames.saturating_add(1);
            if u64::from(self.total_frames) > u64::from(limits.max_frames) {
                return Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(
                    format!("codestream has more than {} frames", limits.max_frames),
                )));
            }
            let rest = codestream
                .get(self.cursor..)
                .ok_or_else(|| unsupported("a truncated frame", "18181-1 F.1"))?;
            let mut frame_reader = BitReader::new(rest);

            let header = read_frame_header(
                &mut frame_reader,
                &self.headers.metadata,
                self.headers.width(),
                self.headers.height(),
                limits,
                &mut self.guard,
            )?;
            let geometry = FrameGeometry::from_header(
                &header,
                self.headers.width(),
                self.headers.height(),
                limits,
                &mut self.guard,
            )?;
            let toc = read_toc(
                &mut frame_reader,
                geometry.num_sections(),
                limits,
                &mut self.guard,
            )?;
            let section_base = self
                .cursor
                .checked_add(
                    usize::try_from(frame_reader.total_bits_read() / 8)
                        .map_err(|_| unsupported("an oversized TOC", "18181-1 F.3.3"))?,
                )
                .ok_or_else(|| unsupported("an oversized TOC", "18181-1 F.3.3"))?;
            let total = usize::try_from(toc.total_size())
                .map_err(|_| unsupported("an oversized frame", "18181-1 F.3.3"))?;
            let next_cursor = section_base
                .checked_add(total)
                .filter(|&end| end <= codestream.len())
                .ok_or_else(|| {
                    unsupported("a frame that overruns the codestream", "18181-1 F.3.3")
                })?;

            let frame_is_visible = header.is_visible();
            if frame_is_visible {
                self.vis_frame_idx += 1;
                self.invis_frame_idx = 0;
            } else {
                self.invis_frame_idx += 1;
            }
            let frame_seed = NoiseFrameSeed {
                vis_frame_idx: self.vis_frame_idx,
                invis_frame_idx: self.invis_frame_idx,
            };

            if frame_is_visible {
                let next_presented = self.presented_frames.saturating_add(1);
                if next_presented > limits.max_presented_frames {
                    return Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(
                        format!(
                            "codestream exceeds max_presented_frames ({})",
                            limits.max_presented_frames
                        ),
                    )));
                }
                let canvas_pixels = u64::from(self.headers.width())
                    .saturating_mul(u64::from(self.headers.height()));
                let next_pixels = self.presented_pixels.saturating_add(canvas_pixels);
                if next_pixels > limits.max_presented_pixels {
                    return Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(
                        format!(
                            "codestream exceeds max_presented_pixels ({})",
                            limits.max_presented_pixels
                        ),
                    )));
                }
                self.presented_frames = next_presented;
                self.presented_pixels = next_pixels;
            }

            let mut yielded_image: Option<DecodedImage> = None;

            if header.is_normal_frame() {
                let capture_pre_ct = header.can_reference() && header.save_before_ct;
                let (image, pre_ct_ref) = decode_frame_with_ref(
                    codestream,
                    section_base,
                    &toc,
                    &geometry,
                    &header,
                    &self.headers,
                    &self.references,
                    &self.lf_frames,
                    frame_seed,
                    capture_pre_ct,
                    limits,
                    &mut self.guard,
                )?;
                self.regular_frames = self.regular_frames.saturating_add(1);

                let trivial =
                    self.regular_frames == 1 && is_identity_blend(&header, &self.headers.metadata);
                if trivial {
                    let keep_canvas =
                        (header.can_reference() && !header.save_before_ct) || !header.is_last;
                    if keep_canvas {
                        self.canvas = Some(canvas_from_image(&image, &self.headers.metadata));
                    } else {
                        self.canvas = None;
                    }
                    if frame_is_visible {
                        yielded_image = Some(image);
                    }
                } else {
                    let frame_canvas = canvas_from_image(&image, &self.headers.metadata);
                    drop(image);
                    let composed = composite_frame(
                        &frame_canvas,
                        &header,
                        &self.headers.metadata,
                        &self.canvases,
                        self.canvas.as_ref(),
                        self.headers.width(),
                        self.headers.height(),
                        &mut self.guard,
                    )?;
                    self.canvas = Some(composed);
                }

                if header.can_reference() {
                    let slot = usize::try_from(header.save_as_reference).unwrap_or(usize::MAX);
                    if header.save_before_ct {
                        *self.references.get_mut(slot).ok_or_else(|| {
                            unsupported("a reference slot past three", "18181-1 F.2")
                        })? = pre_ct_ref;
                    } else {
                        *self.canvases.get_mut(slot).ok_or_else(|| {
                            unsupported("a reference slot past three", "18181-1 F.2")
                        })? = self.canvas.clone();
                    }
                }

                if frame_is_visible && yielded_image.is_none() {
                    let img = if header.is_last {
                        let canvas = self.canvas.take().ok_or_else(|| {
                            unsupported("a codestream with no regular frame", "18181-1 A.1")
                        })?;
                        image_from_canvas(canvas, &self.headers.metadata)
                    } else {
                        let canvas = self.canvas.as_ref().ok_or_else(|| {
                            unsupported("a codestream with no regular frame", "18181-1 A.1")
                        })?;
                        image_from_canvas_ref(canvas, &self.headers.metadata, &mut self.guard)?
                    };
                    yielded_image = Some(img);
                }
            } else if header.frame_type == FrameType::LfFrame {
                let frame = decode_lf_frame(
                    codestream,
                    section_base,
                    &toc,
                    &geometry,
                    &header,
                    &self.headers,
                    limits,
                    &mut self.guard,
                )?;
                let slot = usize::try_from(header.lf_level)
                    .ok()
                    .and_then(|level| level.checked_sub(1))
                    .unwrap_or(usize::MAX);
                *self
                    .lf_frames
                    .get_mut(slot)
                    .ok_or_else(|| unsupported("an LF frame level past four", "18181-1 F.2"))? =
                    Some(frame);
            } else if header.frame_type == FrameType::ReferenceOnly {
                let frame = decode_reference_frame(
                    codestream,
                    section_base,
                    &toc,
                    &geometry,
                    &header,
                    &self.headers,
                    limits,
                    &mut self.guard,
                )?;
                let slot = usize::try_from(header.save_as_reference).unwrap_or(usize::MAX);
                *self
                    .references
                    .get_mut(slot)
                    .ok_or_else(|| unsupported("a reference slot past three", "18181-1 F.2"))? =
                    Some(frame);
            }

            self.cursor = next_cursor;
            if header.is_last {
                self.done = true;
            }

            if let Some(mut image) = yielded_image {
                image =
                    apply_orientation(image, self.headers.metadata.orientation, &mut self.guard)?;
                image.icc_profile = self.icc_profile.clone();
                let timecode = self
                    .headers
                    .metadata
                    .animation
                    .is_some_and(|a| a.have_timecodes)
                    .then_some(header.timecode);
                return Ok(Some(DecodedFrame {
                    image,
                    duration: FrameDuration::from_raw(header.duration),
                    timecode,
                    name: header.name,
                }));
            }

            if self.done {
                return Ok(None);
            }
        }
    }
}

/// Validates and skips an embedded preview frame (18181-1 A.1) without
/// decoding its pixels.
fn skip_preview_frame(
    codestream: &[u8],
    cursor: &mut usize,
    headers: &ImageHeaders,
    limits: &Limits,
    guard: &mut AllocGuard,
) -> Result<()> {
    let Some(preview) = headers.metadata.preview else {
        return Ok(());
    };
    let rest = codestream
        .get(*cursor..)
        .ok_or_else(|| unsupported("a truncated preview frame", "18181-1 A.1"))?;
    let mut frame_reader = BitReader::new(rest);
    let header = read_frame_header(
        &mut frame_reader,
        &headers.metadata,
        preview.width(),
        preview.height(),
        limits,
        guard,
    )?;
    validate_preview_frame_header(&header)?;
    let geometry =
        FrameGeometry::from_header(&header, preview.width(), preview.height(), limits, guard)?;
    let toc = read_toc(&mut frame_reader, geometry.num_sections(), limits, guard)?;
    let section_base = cursor
        .checked_add(
            usize::try_from(frame_reader.total_bits_read() / 8)
                .map_err(|_| unsupported("an oversized preview TOC", "18181-1 A.1"))?,
        )
        .ok_or_else(|| unsupported("an oversized preview TOC", "18181-1 A.1"))?;
    let total = usize::try_from(toc.total_size())
        .map_err(|_| unsupported("an oversized preview frame", "18181-1 A.1"))?;
    let next_cursor = section_base
        .checked_add(total)
        .filter(|&end| end <= codestream.len())
        .ok_or_else(|| {
            unsupported(
                "a preview frame that overruns the codestream",
                "18181-1 A.1",
            )
        })?;
    *cursor = next_cursor;
    Ok(())
}

/// Validates 18181-1 A.1's preview-frame restrictions: self-contained
/// `kRegularFrame` with `lf_level == 0` and `save_as_reference == 0`.
fn validate_preview_frame_header(header: &FrameHeader) -> Result<()> {
    if header.frame_type != FrameType::RegularFrame {
        return Err(DecodeError::out_of_range(
            "preview frame_type",
            "A.1",
            u64::from(header.frame_type.value()),
        ));
    }
    if header.lf_level != 0 {
        return Err(DecodeError::out_of_range(
            "preview lf_level",
            "A.1",
            u64::from(header.lf_level),
        ));
    }
    if header.save_as_reference != 0 {
        return Err(DecodeError::out_of_range(
            "preview save_as_reference",
            "A.1",
            u64::from(header.save_as_reference),
        ));
    }
    Ok(())
}

/// Estimates retained memory footprint of one collected [`DecodedFrame`].
fn frame_retained_bytes(frame: &DecodedFrame) -> u64 {
    let int_bytes: u64 = frame
        .image
        .planes
        .iter()
        .map(|p| (p.samples.len() as u64).saturating_mul(4))
        .fold(0u64, u64::saturating_add);
    let float_bytes: u64 = frame.image.float_planes.as_ref().map_or(0, |planes| {
        planes
            .iter()
            .map(|p| (p.samples.len() as u64).saturating_mul(4))
            .fold(0u64, u64::saturating_add)
    });
    let icc_bytes = frame
        .image
        .icc_profile
        .as_ref()
        .map_or(0, |b| b.len() as u64);
    int_bytes
        .saturating_add(float_bytes)
        .saturating_add(icc_bytes)
        .saturating_add(frame.name.len() as u64)
}

/// Outcome of attempting to decode a single still 8-bit RGB image directly
/// into packed RGB8 row bands via [`try_decode_rgb8_bands`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRgb8Outcome {
    /// The frame qualified for the fused row-band fast path and all rows were
    /// delivered to the callback in order.
    Streamed {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// The stream is valid JPEG XL but requires the general [`decode`] path
    /// (e.g. animation, >8-bit, alpha/extra channels, ICC, HDR/non-sRGB,
    /// orientation, patches/splines/noise, or subsampled chroma).
    Fallback,
}

/// Attempts to decode a single-frame 8-bit sRGB JPEG XL stream directly into
/// packed interleaved RGB8 row bands passed to
/// `on_rows(width, height, y0, num_rows, rgb8)`, avoiding full-frame `f32` and
/// `i32` plane allocations.
///
/// The emitted RGB8 bytes are bit-identical to decoding via [`decode`] and
/// interleaving the 8-bit colour planes. When the stream does not qualify for
/// the direct fast path, returns `Ok(Ok(StreamRgb8Outcome::Fallback))` without
/// invoking `on_rows`.
///
/// # Errors
///
/// Returns `Err(DecodeError)` on malformed JPEG XL input or limit violations,
/// and `Ok(Err(e))` if `on_rows` returns an error.
pub fn try_decode_rgb8_bands<E>(
    data: &[u8],
    limits: &Limits,
    mut on_rows: impl FnMut(u32, u32, u32, u32, &[u8]) -> std::result::Result<(), E>,
) -> Result<std::result::Result<StreamRgb8Outcome, E>> {
    try_decode_rgb8_bands_reusing(data, limits, |w, h, y0, rows, buf| {
        on_rows(w, h, y0, rows, buf.as_slice())
    })
}

/// Like [`try_decode_rgb8_bands`], but passes each band's packed RGB8 bytes as
/// a `&mut Vec<u8>` whose length equals `num_rows * width * 3`. Callers that
/// stream to an async writer may [`std::mem::swap`] it with a recycled buffer
/// to avoid copying the output image.
///
/// # Errors
///
/// Returns `Err(DecodeError)` on malformed JPEG XL input or limit violations,
/// and `Ok(Err(e))` if `on_rows` returns an error.
pub fn try_decode_rgb8_bands_reusing<E>(
    data: &[u8],
    limits: &Limits,
    mut on_rows: impl FnMut(u32, u32, u32, u32, &mut Vec<u8>) -> std::result::Result<(), E>,
) -> Result<std::result::Result<StreamRgb8Outcome, E>> {
    use crate::headers::colour::CustomTransferFunction;
    use crate::headers::enums::{Primaries, TransferFunction, WhitePoint};

    let mut guard = AllocGuard::new(limits);
    let codestream: std::borrow::Cow<'_, [u8]> = if container::is_container(data) {
        std::borrow::Cow::Owned(container::extract_codestream(data, &mut guard)?)
    } else {
        std::borrow::Cow::Borrowed(data)
    };

    let mut reader = BitReader::new(codestream.as_ref());
    let headers = decode_image_headers_metered(&mut reader, limits, &mut guard)?;
    let metadata = &headers.metadata;
    if metadata.colour_encoding.want_icc
        || metadata.preview.is_some()
        || metadata.orientation != Orientation::Identity
        || metadata.num_extra() != 0
        || metadata.colour_encoding.is_grey()
        || metadata.bit_depth.is_float()
        || metadata.bit_depth.bits_per_sample() != 8
    {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }

    reader.zero_pad_to_byte()?;
    let cursor = usize::try_from(reader.total_bits_read() / 8)
        .map_err(|_| unsupported("a codestream larger than the address space", "18181-1 A.1"))?;

    let rest = codestream
        .as_ref()
        .get(cursor..)
        .ok_or_else(|| unsupported("a truncated frame", "18181-1 F.1"))?;
    let mut frame_reader = BitReader::new(rest);
    let header = read_frame_header(
        &mut frame_reader,
        metadata,
        headers.width(),
        headers.height(),
        limits,
        &mut guard,
    )?;
    if !header.is_last
        || !header.is_normal_frame()
        || header.have_crop
        || header.upsampling != 1
        || header.flags.use_lf_frame()
    {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }
    let geometry = FrameGeometry::from_header(
        &header,
        headers.width(),
        headers.height(),
        limits,
        &mut guard,
    )?;
    if geometry.width() != headers.width()
        || geometry.height() != headers.height()
        || geometry.width() == 0
        || geometry.height() == 0
    {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }
    let toc = read_toc(
        &mut frame_reader,
        geometry.num_sections(),
        limits,
        &mut guard,
    )?;
    let section_base = cursor
        .checked_add(
            usize::try_from(frame_reader.total_bits_read() / 8)
                .map_err(|_| unsupported("an oversized TOC", "18181-1 F.3.3"))?,
        )
        .ok_or_else(|| unsupported("an oversized TOC", "18181-1 F.3.3"))?;
    let total = usize::try_from(toc.total_size())
        .map_err(|_| unsupported("an oversized frame", "18181-1 F.3.3"))?;
    if section_base
        .checked_add(total)
        .is_none_or(|end| end > codestream.len())
    {
        return Err(unsupported(
            "a frame that overruns the codestream",
            "18181-1 F.3.3",
        ));
    }

    if header.encoding == Encoding::VarDct {
        let (hshift, vshift) = crate::vardct::lf::jpeg_upsampling_shifts(header.jpeg_upsampling);
        let ce = &metadata.colour_encoding;
        let eligible = header.passes.num_passes == 1
            && !geometry.is_single_section()
            && hshift == [0; 3]
            && vshift == [0; 3]
            && !header.flags.patches()
            && !header.flags.splines()
            && !header.flags.noise()
            && metadata.xyb_encoded
            && ce.white_point == WhitePoint::KD65
            && ce.primaries == Primaries::KSrgb
            && ce.tf == CustomTransferFunction::Enumerated(TransferFunction::KSrgb);
        if !eligible {
            return Ok(Ok(StreamRgb8Outcome::Fallback));
        }
        return decode_vardct_rgb8_bands(
            codestream.as_ref(),
            section_base,
            &toc,
            &geometry,
            &header,
            &headers,
            &mut guard,
            &mut on_rows,
        );
    }

    if header.encoding == Encoding::Modular {
        let eligible = header.passes.num_passes == 1
            && !geometry.is_single_section()
            && !metadata.xyb_encoded
            && !header.do_ycbcr
            && !header.flags.patches()
            && !header.flags.splines()
            && !header.flags.noise()
            && !header.restoration_filter.gab
            && header.restoration_filter.epf.iters == 0;
        if !eligible {
            return Ok(Ok(StreamRgb8Outcome::Fallback));
        }
        return decode_modular_rgb8_bands(
            codestream.as_ref(),
            section_base,
            &toc,
            &geometry,
            &header,
            &headers,
            &mut guard,
            &mut on_rows,
        );
    }

    Ok(Ok(StreamRgb8Outcome::Fallback))
}

/// Decodes a single still JPEG XL image (strict: rejects animations or
/// multi-page codestreams with [`DecodeError::MultipleFrames`]).
///
/// Accepts either a naked codestream (starting `FF 0A`) or a Part 2 container,
/// transparently skips any embedded preview frame, and composites all
/// zero-duration still layers into the final image.
///
/// # Errors
///
/// [`DecodeError::MultipleFrames`] if the codestream contains more than one
/// presented frame (use [`decode_frames`] or [`decode_first_frame`] instead),
/// [`DecodeError::InvalidSignature`] if the bytes are not JPEG XL, and any
/// header, frame, modular or entropy error otherwise.
pub fn decode(data: &[u8], limits: &Limits) -> Result<DecodedImage> {
    let mut decoder = FrameDecoder::new(data, limits)?;
    let Some(first) = decoder.next_frame()? else {
        return Err(unsupported(
            "a codestream with no regular frame",
            "18181-1 A.1",
        ));
    };
    if !decoder.is_finished() {
        return Err(DecodeError::MultipleFrames);
    }
    Ok(first.image)
}

/// Decodes only the first presented frame of a still image, animation, or
/// multi-page JPEG XL codestream.
pub fn decode_first_frame(data: &[u8], limits: &Limits) -> Result<DecodedImage> {
    let mut decoder = FrameDecoder::new(data, limits)?;
    let Some(first) = decoder.next_frame()? else {
        return Err(unsupported(
            "a codestream with no regular frame",
            "18181-1 A.1",
        ));
    };
    Ok(first.image)
}

/// Decodes the embedded preview frame (18181-1 A.1), if the codestream carries
/// one (`metadata.have_preview`), returning `Ok(None)` otherwise.
pub fn decode_preview(data: &[u8], limits: &Limits) -> Result<Option<DecodedImage>> {
    let mut guard = AllocGuard::new(limits);
    let extracted;
    let codestream = if container::is_container(data) {
        extracted = container::extract_codestream(data, &mut guard)?;
        extracted.as_slice()
    } else {
        data
    };

    let mut reader = BitReader::new(codestream);
    let headers = decode_image_headers_metered(&mut reader, limits, &mut guard)?;
    let icc_profile = if headers.metadata.colour_encoding.want_icc {
        Some(crate::icc::read_icc_profile(&mut reader, &mut guard)?)
    } else {
        None
    };

    let Some(preview) = headers.metadata.preview else {
        return Ok(None);
    };

    reader.zero_pad_to_byte()?;
    let cursor = usize::try_from(reader.total_bits_read() / 8)
        .map_err(|_| unsupported("a codestream larger than the address space", "18181-1 A.1"))?;
    let rest = codestream
        .get(cursor..)
        .ok_or_else(|| unsupported("a truncated preview frame", "18181-1 A.1"))?;
    let mut frame_reader = BitReader::new(rest);
    let header = read_frame_header(
        &mut frame_reader,
        &headers.metadata,
        preview.width(),
        preview.height(),
        limits,
        &mut guard,
    )?;
    validate_preview_frame_header(&header)?;
    let geometry = FrameGeometry::from_header(
        &header,
        preview.width(),
        preview.height(),
        limits,
        &mut guard,
    )?;
    let toc = read_toc(
        &mut frame_reader,
        geometry.num_sections(),
        limits,
        &mut guard,
    )?;
    let section_base = cursor
        .checked_add(
            usize::try_from(frame_reader.total_bits_read() / 8)
                .map_err(|_| unsupported("an oversized preview TOC", "18181-1 A.1"))?,
        )
        .ok_or_else(|| unsupported("an oversized preview TOC", "18181-1 A.1"))?;
    let total = usize::try_from(toc.total_size())
        .map_err(|_| unsupported("an oversized preview frame", "18181-1 A.1"))?;
    let _end = section_base
        .checked_add(total)
        .filter(|&e| e <= codestream.len())
        .ok_or_else(|| {
            unsupported(
                "a preview frame that overruns the codestream",
                "18181-1 A.1",
            )
        })?;

    let references: ReferenceSlots = [None, None, None, None];
    let lf_frames: LfFrameSlots = [None, None, None, None];
    let (mut image, _) = decode_frame_with_ref(
        codestream,
        section_base,
        &toc,
        &geometry,
        &header,
        &headers,
        &references,
        &lf_frames,
        NoiseFrameSeed {
            vis_frame_idx: 1,
            invis_frame_idx: 0,
        },
        false,
        limits,
        &mut guard,
    )?;
    image = apply_orientation(image, headers.metadata.orientation, &mut guard)?;
    image.icc_profile = icc_profile;
    Ok(Some(image))
}

/// Decodes all presented frames of a still image, animation, or multi-page
/// codestream into a [`DecodedSequence`], bounded by
/// [`Limits::max_collected_frame_bytes`].
pub fn decode_frames(data: &[u8], limits: &Limits) -> Result<DecodedSequence> {
    let mut decoder = FrameDecoder::new(data, limits)?;
    let animation = decoder.animation().copied();
    let mut frames = Vec::new();
    let mut collected_bytes = 0u64;
    while let Some(frame) = decoder.next_frame()? {
        let bytes = frame_retained_bytes(&frame);
        let next_total = collected_bytes.saturating_add(bytes);
        if next_total > limits.max_collected_frame_bytes {
            return Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(
                format!(
                    "collected frames would require {next_total} bytes, exceeding max_collected_frame_bytes ({})",
                    limits.max_collected_frame_bytes
                ),
            )));
        }
        collected_bytes = next_total;
        frames.push(frame);
    }
    if frames.is_empty() {
        return Err(unsupported(
            "a codestream with no regular frame",
            "18181-1 A.1",
        ));
    }
    Ok(DecodedSequence { animation, frames })
}

/// Applies Table D.4's orientation transform to a decoded image.
///
/// Everything upstream of here works on the stored sample grid: `SizeHeader`,
/// every frame rectangle and every group coordinate are pre-orientation (F.2
/// says so in as many words), and D.3.2 puts the turn at the very end. So this
/// is a pure permutation of samples, applied identically to the integer planes
/// and to the float planes where they exist, and it swaps the reported
/// dimensions for the four transposing rows of Table D.4.
///
/// # Errors
///
/// Allocation rejection for the transformed copy.
/// Finishes a smoothed LF stage into display pixels at 1/8 resolution.
///
/// The full VarDCT tail (HfGlobal, pass groups, IDCT render waves, Annex J
/// restoration, Annex K features, K.2 upsampling) is skipped outright: the
/// gathered LF planes are already dequantized XYB, so only Annex L's colour
/// finish runs, at LF size. Patches, splines and noise are ignored by design —
/// an LF image is a preview, and the full decode remains the reference.
fn finish_lf_frame(
    lf_groups: &[LfGroupState],
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    guard: &mut AllocGuard,
) -> Result<DecodedImage> {
    let metadata = &headers.metadata;
    let [x, y, b] = gather_lf_frame(lf_groups, geometry, guard)?;
    let (width, height) = (x.width, x.height);
    let mut planes = crate::vardct::render::ColourPlanes {
        width,
        height,
        planes: [x.samples, y.samples, b.samples],
    };
    // L.1, mirrored from the full tail: Y'CbCr is already gamma-encoded,
    // XYB goes through the opsin inverse and the transfer function.
    if header.do_ycbcr {
        crate::vardct::render::ycbcr_to_rgb(&mut planes);
    } else {
        crate::vardct::render::to_linear_srgb(&mut planes, &opsin_inverse(metadata));
        apply_transfer_function(&mut planes, metadata)?;
    }
    let extra = crate::vardct::render::ExtraPlanes {
        width,
        height,
        planes: Vec::new(),
    };
    assemble_float_at(planes, extra, metadata, width, height)
}

/// Whether an LF-only decode serves a `max_w × max_h` request for a
/// `full_w × full_h` image: the request must actually downscale, and the LF
/// grid must resolve at least half the requested pixels per long edge.
///
/// The 2× rule bounds how much smaller an LF-served thumbnail can be than a
/// full-decode one (at most 2× per axis — 500×375 instead of 512×384 for a
/// 4000×3000 photo at edge 512), while medium and small images keep the
/// exact full path. Long edges only, so orientation swaps cannot flip it.
#[must_use]
pub fn lf_serves(full_w: u32, full_h: u32, max_w: u32, max_h: u32) -> bool {
    let full_max = u64::from(full_w.max(full_h));
    if full_max == 0 {
        return false;
    }
    let want = u64::from(max_w.max(max_h)).min(full_max);
    if want >= full_max {
        // Nothing to gain by resolving less; stay exact.
        return false;
    }
    want <= 2 * full_max.div_ceil(8)
}

/// Quantized 8x8 DCT coefficient planes and dequantization parameters extracted
/// from a single `kVarDCT` frame for Part 2 Annex A JPEG reconstruction.
pub(crate) struct DecodedJpegVardct {
    pub headers: ImageHeaders,
    pub icc_profile: Option<Vec<u8>>,
    pub header: FrameHeader,
    pub lf_dequant: crate::vardct::quantizer::LfChannelDequantization,
    pub quantizer: crate::vardct::quantizer::Quantizer,
    pub dequant_matrices: crate::vardct::dequant_matrix::DequantMatrices,
    /// Per-JXL-channel (`[X/Cb, Y, B/Cr]`) block grid dimensions `(blocks_w, blocks_h)`.
    pub channel_dims: [(usize, usize); 3],
    /// Per-JXL-channel (`[X/Cb, Y, B/Cr]`) quantized 8x8 blocks in row-major order.
    /// Element `0` holds the raw `LfQuant` integer; elements `1..64` hold the
    /// raw `HfCoefficients` quantized integers in natural `(row * 8 + col)` order.
    pub blocks: [Vec<[i32; 64]>; 3],
    /// `LfChannelCorrelation` bundle (I.2.3) for 4:4:4 CfL undo.
    pub lf_chan_corr: crate::vardct::quantizer::LfChannelCorrelation,
    /// Per-64x64-tile HF CfL `(k_x, k_b)` grid across the frame (row-major by
    /// `cfl_tiles_w = ceil(width / 64)`), populated when `!subsampled`.
    pub hf_cfl_tiles: Vec<(f32, f32)>,
    pub cfl_tiles_w: usize,
    /// `extra_precision` from the first LF group (0 for standard JPEG recompression).
    pub extra_precision: u8,
    /// Representative `HfMul` from block (0, 0) (1 for standard JPEG recompression).
    pub first_hf_mul: u32,
}

/// Decodes a single-frame `kVarDCT` codestream only through quantized LF/HF
/// coefficients and dequantization matrices (stopping before I.5/I.9 rendering)
/// for Part 2 Annex A JPEG bitstream reconstruction.
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "channel index c is bounded to 0..3 over fixed 3-element arrays, block indices r/col are 0..8 over [i32; 64], and LF/tile coordinates originate from u32 frame dimensions"
)]
pub(crate) fn decode_vardct_for_jpeg(
    codestream: &[u8],
    limits: &Limits,
    guard: &mut AllocGuard,
) -> Result<DecodedJpegVardct> {
    use crate::vardct::dequant_matrix::{RawMatrixContext, read_hf_global_params_with};
    use crate::vardct::hf_coeff::{HfCoefficients, HfGroupParams, read_hf_passes};

    let mut reader = BitReader::new(codestream);
    let headers = decode_image_headers_metered(&mut reader, limits, guard)?;
    let icc_profile = if headers.metadata.colour_encoding.want_icc {
        Some(crate::icc::read_icc_profile(&mut reader, guard)?)
    } else {
        None
    };
    reader.zero_pad_to_byte()?;
    let mut cursor = usize::try_from(reader.total_bits_read() / 8)
        .map_err(|_| unsupported("a codestream larger than the address space", "18181-1 A.1"))?;
    skip_preview_frame(codestream, &mut cursor, &headers, limits, guard)?;

    let rest = codestream
        .get(cursor..)
        .ok_or_else(|| unsupported("a truncated frame", "18181-1 F.1"))?;
    let mut frame_reader = BitReader::new(rest);
    let header = read_frame_header(
        &mut frame_reader,
        &headers.metadata,
        headers.width(),
        headers.height(),
        limits,
        guard,
    )?;
    if header.encoding != Encoding::VarDct || !header.is_normal_frame() {
        return Err(unsupported(
            "JPEG reconstruction of a non-VarDCT frame",
            "18181-2 A.1",
        ));
    }
    let geometry =
        FrameGeometry::from_header(&header, headers.width(), headers.height(), limits, guard)?;
    let toc = read_toc(&mut frame_reader, geometry.num_sections(), limits, guard)?;
    let base = cursor
        .checked_add(
            usize::try_from(frame_reader.total_bits_read() / 8)
                .map_err(|_| unsupported("an oversized TOC", "18181-1 F.3.3"))?,
        )
        .ok_or_else(|| unsupported("an oversized TOC", "18181-1 F.3.3"))?;

    let (hshift, vshift) = crate::vardct::lf::jpeg_upsampling_shifts(header.jpeg_upsampling);
    let (max_h, max_v) = crate::vardct::lf::jpeg_upsampling_max_shifts(header.jpeg_upsampling);
    let subsampled = hshift != [0; 3] || vshift != [0; 3];

    let modular_options = ModularOptions {
        stream_index: 0,
        bits_per_sample: headers.metadata.bit_depth.bits_per_sample(),
        ..ModularOptions::level10()
    };
    let single = geometry.is_single_section();
    let whole = section_slice(codestream, base, &toc, 0)?;
    let mut single_reader = BitReader::new(whole);
    let lf_frames: LfFrameSlots = [None, None, None, None];

    let LfStageOutput {
        lf_groups,
        lf_dequant,
        vardct,
        global_tree,
        use_lf_frame,
        ..
    } = decode_lf_stage(
        codestream,
        base,
        &toc,
        &geometry,
        &header,
        &headers,
        &lf_frames,
        single,
        &mut single_reader,
        modular_options,
        guard,
    )?;

    let num_lf_groups = geometry.num_lf_groups();
    let num_groups = geometry.num_groups();
    let (hf_params, mut passes) = {
        let mut owned;
        let reader: &mut BitReader<'_> = if single {
            &mut single_reader
        } else {
            owned = BitReader::new(section_slice(
                codestream,
                base,
                &toc,
                usize::try_from(1 + num_lf_groups).unwrap_or(0),
            )?);
            &mut owned
        };
        let raw_ctx = RawMatrixContext {
            options: modular_options,
            tree_source: tree_source(global_tree.as_ref(), true),
            geometry: &geometry,
        };
        let params = read_hf_global_params_with(reader, num_groups, Some(&raw_ctx), guard)?;
        let passes = read_hf_passes(
            reader,
            header.passes.num_passes,
            vardct.hf_block_ctx.nb_block_ctx(),
            params.num_hf_presets,
            guard,
        )?;
        (params, passes)
    };

    let lf_dim = geometry.group_dim() * 8;
    let lf_groups_x = geometry.width().div_ceil(lf_dim);
    let mut group_varblocks = bucket_varblocks_by_group(&geometry, &lf_groups, hshift, vshift)?;
    let mut groups: Vec<GroupState> = Vec::with_capacity(
        usize::try_from(num_groups)
            .map_err(|_| unsupported("an oversized group grid", "18181-1 G.4"))?,
    );
    for group in 0..num_groups {
        let rect = geometry
            .group_rect(group)
            .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
        let lf_index =
            u64::from(rect.y0 / lf_dim) * u64::from(lf_groups_x) + u64::from(rect.x0 / lf_dim);
        let slot = usize::try_from(group).unwrap_or(usize::MAX);
        let varblocks = group_varblocks
            .get_mut(slot)
            .map(std::mem::take)
            .unwrap_or_default();
        let coefficients = HfCoefficients::new(&varblocks, guard)?;
        groups.push(GroupState {
            group,
            lf_index,
            varblocks,
            coefficients,
        });
    }
    let mut hf_scratch = crate::vardct::hf_coeff::HfDecodeScratch::default();
    for pass in 0..header.passes.num_passes {
        let (orders, histograms) = passes.split_pass(pass as usize)?;
        for group in 0..num_groups {
            let rect = geometry
                .group_rect(group)
                .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
            let blocks_w = rect.width.div_ceil(8 << max_h) << max_h;
            let blocks_h = rect.height.div_ceil(8 << max_v) << max_v;

            let slot = usize::try_from(group).unwrap_or(usize::MAX);
            let gstate = groups
                .get_mut(slot)
                .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;

            let section = 2 + num_lf_groups + num_groups * u64::from(pass) + group;
            let group_params = HfGroupParams {
                shift: header.passes.shift_for(pass),
                blocks_w,
                blocks_h,
                num_hf_presets: hf_params.num_hf_presets,
                lf_idx_is_zero: use_lf_frame,
            };
            let mut owned;
            let reader: &mut BitReader<'_> = if single {
                &mut single_reader
            } else {
                owned = BitReader::new(section_slice(
                    codestream,
                    base,
                    &toc,
                    usize::try_from(section).unwrap_or(0),
                )?);
                &mut owned
            };
            crate::vardct::hf_coeff::decode_hf_group_subsampled_with_scratch(
                reader,
                &group_params,
                hshift,
                vshift,
                &gstate.varblocks,
                &orders,
                histograms,
                &vardct.hf_block_ctx,
                &mut gstate.coefficients,
                &mut hf_scratch,
                guard,
            )?;
        }
    }

    // Assemble per-channel 8x8 block grids in [X/Cb, Y, B/Cr] order.
    let mcu_cols = geometry.width().div_ceil(8 << max_h);
    let mcu_rows = geometry.height().div_ceil(8 << max_v);
    let mut channel_dims = [(0usize, 0usize); 3];
    let mut blocks: [Vec<[i32; 64]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for c in 0..3 {
        let bw = usize::try_from(mcu_cols << (max_h - hshift[c]))
            .map_err(|_| unsupported("oversized block grid", "18181-2 A.6"))?;
        let bh = usize::try_from(mcu_rows << (max_v - vshift[c]))
            .map_err(|_| unsupported("oversized block grid", "18181-2 A.6"))?;
        let total = bw
            .checked_mul(bh)
            .ok_or_else(|| unsupported("oversized block grid", "18181-2 A.6"))?;
        guard.charge((total as u64).saturating_mul(64 * 4))?;
        channel_dims[c] = (bw, bh);
        blocks[c] = vec![[0i32; 64]; total];
    }

    // Scatter DC (LfQuant) from each LF group.
    let extra_precision = lf_groups
        .first()
        .and_then(|g| g.quant.as_ref())
        .map_or(0, |q| q.extra_precision);
    for (lf_idx, lf_state) in lf_groups.iter().enumerate() {
        let Some(q) = lf_state.quant.as_ref() else {
            return Err(unsupported(
                "JPEG reconstruction without LfQuant",
                "18181-2 A.6",
            ));
        };
        let lf_rect = geometry
            .lf_group_rect(lf_idx as u64)
            .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
        let planes = [&q.x, &q.y, &q.b];
        for c in 0..3 {
            let (bw, bh) = channel_dims[c];
            let ox = ((lf_rect.x0 / 8) >> hshift[c]) as usize;
            let oy = ((lf_rect.y0 / 8) >> vshift[c]) as usize;
            let ch = planes[c];
            for y in 0..ch.height() as usize {
                for x in 0..ch.width() as usize {
                    let gx = ox + x;
                    let gy = oy + y;
                    if gx < bw
                        && gy < bh
                        && let Some(blk) = blocks[c].get_mut(gy * bw + gx)
                    {
                        blk[0] = ch.get(x as u32, y as u32);
                    }
                }
            }
        }
    }

    // Scatter AC (HfCoefficients) from each PassGroup.
    let mut first_hf_mul = 1u32;
    let mut saw_vb = false;
    for gstate in &groups {
        let rect = geometry
            .group_rect(gstate.group)
            .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
        let group_bx0 = rect.x0 / 8;
        let group_by0 = rect.y0 / 8;
        for (vb_idx, vb) in gstate.varblocks.iter().enumerate() {
            if !saw_vb {
                first_hf_mul = vb.hf_mul;
                saw_vb = true;
            }
            if vb.transform != jpxl_core::varblock::TransformType::Dct8x8 {
                return Err(unsupported(
                    "JPEG reconstruction of a non-DCT8 varblock",
                    "18181-2 A.6",
                ));
            }
            let abs_bx = group_bx0 + vb.bx;
            let abs_by = group_by0 + vb.by;
            for c in 0..3 {
                if (vb.bx & ((1u32 << hshift[c]) - 1)) != 0
                    || (vb.by & ((1u32 << vshift[c]) - 1)) != 0
                {
                    continue;
                }
                let gx = (abs_bx >> hshift[c]) as usize;
                let gy = (abs_by >> vshift[c]) as usize;
                let (bw, bh) = channel_dims[c];
                if gx >= bw || gy >= bh {
                    continue;
                }
                let qblock = gstate.coefficients.block(vb_idx, c)?;
                let dst = blocks[c]
                    .get_mut(gy * bw + gx)
                    .ok_or_else(|| unsupported("block index out of range", "18181-2 A.6"))?;
                for r in 0..8 {
                    for col in 0..8 {
                        if r == 0 && col == 0 {
                            continue;
                        }
                        if let Some(&val) = qblock.as_slice().get(r * 8 + col) {
                            dst[r * 8 + col] = val;
                        }
                    }
                }
            }
        }
    }

    // Collect per-64x64-tile HF CfL `(k_x, k_b)` factors for 4:4:4 JPEG
    // reconstruction (skipped when any channel is subsampled per I.6).
    let cfl_tiles_w = usize::try_from(geometry.width().div_ceil(64)).unwrap_or(1);
    let cfl_tiles_h = usize::try_from(geometry.height().div_ceil(64)).unwrap_or(1);
    let mut hf_cfl_tiles = vec![(0.0f32, 0.0f32); cfl_tiles_w * cfl_tiles_h];
    if !subsampled {
        for (lf_idx, lf_state) in lf_groups.iter().enumerate() {
            let lf_rect = geometry
                .lf_group_rect(lf_idx as u64)
                .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
            let tx0 = (lf_rect.x0 / 64) as usize;
            let ty0 = (lf_rect.y0 / 64) as usize;
            let tw = lf_rect.width.div_ceil(64) as usize;
            let th = lf_rect.height.div_ceil(64) as usize;
            for ly in 0..th {
                for lx in 0..tw {
                    let gx = tx0 + lx;
                    let gy = ty0 + ly;
                    if gx < cfl_tiles_w
                        && gy < cfl_tiles_h
                        && let Some(slot) = hf_cfl_tiles.get_mut(gy * cfl_tiles_w + gx)
                    {
                        *slot = lf_state.cfl.at(lx as u32, ly as u32);
                    }
                }
            }
        }
    }

    Ok(DecodedJpegVardct {
        headers,
        icc_profile,
        header,
        lf_dequant,
        quantizer: vardct.quantizer,
        dequant_matrices: hf_params.matrices,
        channel_dims,
        blocks,
        lf_chan_corr: vardct.lf_chan_corr,
        hf_cfl_tiles,
        cfl_tiles_w,
        extra_precision,
        first_hf_mul,
    })
}

/// Decodes the first displayed regular frame's LF image: a preview at 1/8
/// resolution (`ceil(width / 8)` × `ceil(height / 8)` of the stored frame)
/// without touching any HF section.
///
/// LF (`kLFFrame`) reference frames ahead of it are decoded normally — they
/// are already LF-sized and a `kUseLfFrame` frame reads them back.
/// `kReferenceOnly` frames are skipped without decoding: nothing an LF image
/// keeps (no patches, no blending, no extra channels) can read them.
///
/// The result is a [`DecodedImage`] like [`decode`]'s, oriented and
/// ICC-attached, with integer and unclipped float planes. It is *not*
/// bit-identical to a downsampled full decode: HF detail, restoration
/// filters and image features are absent by construction.
///
/// Anything LF cannot represent is a typed [`DecodeError::Unsupported`] —
/// never wrong pixels — so callers fall back to [`decode`] plus a downsample:
/// non-VarDCT frames, frames with extra channels (alpha lives in the HF
/// sections' modular data), non-trivially blended frames, and every
/// construct [`decode`] itself refuses.
pub fn decode_lf(data: &[u8], limits: &Limits) -> Result<DecodedImage> {
    let mut guard = AllocGuard::new(limits);
    let extracted;
    let codestream = if container::is_container(data) {
        extracted = container::extract_codestream(data, &mut guard)?;
        extracted.as_slice()
    } else {
        data
    };

    let mut reader = BitReader::new(codestream);
    let headers = decode_image_headers_metered(&mut reader, limits, &mut guard)?;

    // A.1, mirrored from `decode`: the ICC profile sits between the headers
    // and the first frame with no alignment in between and must be consumed
    // even though an LF image never applies it.
    let icc_profile = if headers.metadata.colour_encoding.want_icc {
        Some(crate::icc::read_icc_profile(&mut reader, &mut guard)?)
    } else {
        None
    };

    // F.1: each frame is byte-aligned by ZeroPadToByte() before it is read.
    reader.zero_pad_to_byte()?;
    let mut cursor = usize::try_from(reader.total_bits_read() / 8)
        .map_err(|_| unsupported("a codestream larger than the address space", "18181-1 A.1"))?;

    skip_preview_frame(codestream, &mut cursor, &headers, limits, &mut guard)?;

    let mut lf_frames: LfFrameSlots = [None, None, None, None];
    let mut frames = 0u32;
    loop {
        frames += 1;
        if u64::from(frames) > u64::from(limits.max_frames) {
            return Err(DecodeError::Core(jpxl_core::JpxlError::LimitExceeded(
                format!("codestream has more than {} frames", limits.max_frames),
            )));
        }
        let rest = codestream
            .get(cursor..)
            .ok_or_else(|| unsupported("a truncated frame", "18181-1 F.1"))?;
        let mut frame_reader = BitReader::new(rest);

        let header = read_frame_header(
            &mut frame_reader,
            &headers.metadata,
            headers.width(),
            headers.height(),
            limits,
            &mut guard,
        )?;
        let geometry = FrameGeometry::from_header(
            &header,
            headers.width(),
            headers.height(),
            limits,
            &mut guard,
        )?;
        let toc = read_toc(
            &mut frame_reader,
            geometry.num_sections(),
            limits,
            &mut guard,
        )?;
        let section_base = cursor
            + usize::try_from(frame_reader.total_bits_read() / 8)
                .map_err(|_| unsupported("an oversized TOC", "18181-1 F.3.3"))?;

        if header.frame_type == FrameType::RegularFrame {
            if header.encoding != Encoding::VarDct {
                return Err(unsupported(
                    "an LF preview of a non-VarDCT frame",
                    "18181-1 G.1",
                ));
            }
            if headers.metadata.num_extra() != 0 {
                // Alpha rides the pass groups' modular data, which LF skips.
                return Err(unsupported(
                    "an LF preview with extra channels",
                    "18181-1 G.4.2",
                ));
            }
            // Any regular frame reached here is the first: LF returns below,
            // so a second one is unreachable. Only a trivially blended
            // first frame is its own image; anything else needs the full
            // F.2 composite.
            if !is_identity_blend(&header, &headers.metadata) {
                return Err(unsupported(
                    "an LF preview of a blended frame",
                    "18181-1 F.2",
                ));
            }
            check_supported_vardct(&header, &headers.metadata)?;

            let modular_options = ModularOptions {
                stream_index: 0,
                bits_per_sample: headers.metadata.bit_depth.bits_per_sample(),
                ..ModularOptions::level10()
            };
            let single = geometry.is_single_section();
            let whole = section_slice(codestream, section_base, &toc, 0)?;
            let mut single_reader = BitReader::new(whole);
            let stage = decode_lf_stage(
                codestream,
                section_base,
                &toc,
                &geometry,
                &header,
                &headers,
                &lf_frames,
                single,
                &mut single_reader,
                modular_options,
                &mut guard,
            )?;
            let image =
                finish_lf_frame(&stage.lf_groups, &geometry, &header, &headers, &mut guard)?;
            // D.3.2, mirrored from `decode`: orientation applies to the
            // finished image, whole-image, at the very end.
            let mut image = apply_orientation(image, headers.metadata.orientation, &mut guard)?;
            image.icc_profile = icc_profile;
            return Ok(image);
        } else if header.frame_type == FrameType::LfFrame {
            // F.2, mirrored from `decode`: recorded as
            // `LFFrame[lf_level - 1]`, never displayed — but a later
            // `kUseLfFrame` regular frame reads it back, so decode it.
            let frame = decode_lf_frame(
                codestream,
                section_base,
                &toc,
                &geometry,
                &header,
                &headers,
                limits,
                &mut guard,
            )?;
            let slot = usize::try_from(header.lf_level)
                .ok()
                .and_then(|level| level.checked_sub(1))
                .unwrap_or(usize::MAX);
            *lf_frames
                .get_mut(slot)
                .ok_or_else(|| unsupported("an LF frame level past four", "18181-1 F.2"))? =
                Some(frame);
        } else if header.frame_type == FrameType::ReferenceOnly {
            // F.2: parked unread. A reference frame exists for K.3 patches,
            // blending sources and animation slots — all full-decode
            // constructs an LF image never touches — so unlike `decode`
            // there is nothing to decode it into. The cursor advance below
            // still skips it exactly.
        } else {
            return Err(unsupported("kSkipProgressive frames", "18181-1 F.2"));
        }

        let total = usize::try_from(toc.total_size())
            .map_err(|_| unsupported("an oversized frame", "18181-1 F.3.3"))?;
        cursor = section_base
            .checked_add(total)
            .ok_or_else(|| unsupported("a frame that overruns the codestream", "18181-1 F.3.3"))?;
        if header.is_last {
            break;
        }
    }

    Err(unsupported(
        "a codestream with no regular frame",
        "18181-1 A.1",
    ))
}

fn apply_orientation(
    image: DecodedImage,
    orientation: Orientation,
    guard: &mut AllocGuard,
) -> Result<DecodedImage> {
    if orientation == Orientation::Identity {
        return Ok(image);
    }
    let (src_width, src_height) = (image.width, image.height);
    let (width, height) = orientation.displayed_size(src_width, src_height);
    let cells = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| DecodeError::out_of_range("image area", "D.3.2", u64::from(width)))?;
    let float_count = image.float_planes.as_ref().map_or(0, Vec::len);
    guard.charge(cells * 4 * (image.planes.len() + float_count) as u64)?;

    let planes = image
        .planes
        .iter()
        .map(|plane| Plane {
            width,
            height,
            bits_per_sample: plane.bits_per_sample,
            samples: turn(width, height, src_width, src_height, orientation, |x, y| {
                plane.get(x, y)
            }),
        })
        .collect();
    let float_planes = image.float_planes.as_ref().map(|planes| {
        planes
            .iter()
            .map(|plane| FloatPlane {
                width,
                height,
                samples: turn(width, height, src_width, src_height, orientation, |x, y| {
                    plane.get(x, y)
                }),
            })
            .collect()
    });
    Ok(DecodedImage {
        width,
        height,
        planes,
        num_colour_channels: image.num_colour_channels,
        icc_profile: image.icc_profile,
        float_planes,
        colour_encoding: image.colour_encoding,
        tone_mapping: image.tone_mapping,
    })
}

/// Rasterises one plane through [`Orientation::source_of`].
fn turn<T>(
    width: u32,
    height: u32,
    src_width: u32,
    src_height: u32,
    orientation: Orientation,
    sample: impl Fn(u32, u32) -> T,
) -> Vec<T> {
    let mut out = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = orientation.source_of(x, y, src_width, src_height);
            out.push(sample(sx, sy));
        }
    }
    out
}

/// The four `Reference[]` slots as F.2's blending reads them.
type CanvasSlots = [Option<Canvas>; NUM_REFERENCE_SLOTS];

/// Whether compositing this frame is the identity, so the frame's own planes
/// are the result.
///
/// True exactly when the frame covers the canvas and every one of its
/// blending rules — the colour one and each extra channel's — is `kReplace`.
/// That is F.2's `resets_canvas` extended over the extra channels: under it no
/// sample of any source buffer can reach the output, so there is nothing to
/// composite and the integer planes survive untouched.
fn is_identity_blend(header: &FrameHeader, metadata: &ImageMetadata) -> bool {
    if header.have_crop {
        return false;
    }
    if header.blending_info.mode != BlendMode::Replace {
        return false;
    }
    header
        .ec_blending_info
        .iter()
        .take(metadata.num_extra())
        .all(|info| info.mode == BlendMode::Replace)
}

/// A decoded frame as a display-space [`Canvas`].
///
/// The float planes are authoritative where they exist (`kVarDCT`, which has
/// already been through Annex L); a modular frame is integral, so G.4.2's
/// interpretation by bit depth is applied here — `value / ((1 << bits) - 1)`,
/// per channel, colour and extra alike.
fn canvas_from_image(image: &DecodedImage, metadata: &ImageMetadata) -> Canvas {
    let num_colour = image.num_colour_channels;
    let mut colour = Vec::with_capacity(num_colour);
    let mut extra = Vec::with_capacity(metadata.num_extra());
    match image.float_planes.as_ref() {
        Some(planes) => {
            for (index, plane) in planes.iter().enumerate() {
                if index < num_colour {
                    colour.push(plane.samples.clone());
                } else {
                    extra.push(plane.samples.clone());
                }
            }
        }
        None => {
            for (index, plane) in image.planes.iter().enumerate() {
                let max = plane.max_value() as f32;
                let samples: Vec<f32> = plane.samples.iter().map(|&v| v as f32 / max).collect();
                if index < num_colour {
                    colour.push(samples);
                } else {
                    extra.push(samples);
                }
            }
        }
    }
    Canvas {
        width: image.width,
        height: image.height,
        colour,
        extra,
    }
}

/// A composited canvas as the returned [`DecodedImage`].
///
/// The floats are the result; the integer planes are their quantization to
/// each channel's own bit depth, exactly as [`assemble_float`] does it for a
/// single `kVarDCT` frame.
fn image_from_canvas(canvas: Canvas, metadata: &ImageMetadata) -> DecodedImage {
    let (width, height) = (canvas.width, canvas.height);
    let num_colour = canvas.colour.len();
    let colour_bits = metadata.bit_depth.bits_per_sample();
    let mut planes = Vec::with_capacity(num_colour + canvas.extra.len());
    let mut float_planes = Vec::with_capacity(num_colour + canvas.extra.len());
    let mut push = |samples: Vec<f32>, bits: u32| {
        let max = if bits >= 32 {
            f32::from(u16::MAX)
        } else {
            ((1u32 << bits) - 1) as f32
        };
        let quantized = samples
            .iter()
            .map(|v| {
                let scaled = (v * max).round();
                if scaled.is_finite() {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "the value is clamped to [0, max] first"
                    )]
                    let quantized = scaled.clamp(0.0, max) as i32;
                    quantized
                } else {
                    0
                }
            })
            .collect();
        planes.push(Plane {
            width,
            height,
            bits_per_sample: bits,
            samples: quantized,
        });
        float_planes.push(FloatPlane {
            width,
            height,
            samples,
        });
    };
    for samples in canvas.colour {
        push(samples, colour_bits);
    }
    for (index, samples) in canvas.extra.into_iter().enumerate() {
        let bits = metadata
            .ec_info
            .get(index)
            .map_or(8, |info| info.bit_depth.bits_per_sample());
        push(samples, bits);
    }
    DecodedImage {
        width,
        height,
        planes,
        num_colour_channels: num_colour,
        icc_profile: None,
        float_planes: Some(float_planes),
        colour_encoding: metadata.colour_encoding,
        tone_mapping: metadata.tone_mapping,
    }
}

/// Builds a [`DecodedImage`] from a borrowed [`Canvas`] without consuming it,
/// metering the copy through `guard`.
fn image_from_canvas_ref(
    canvas: &Canvas,
    metadata: &ImageMetadata,
    guard: &mut AllocGuard,
) -> Result<DecodedImage> {
    let (width, height) = (canvas.width, canvas.height);
    let num_colour = canvas.colour.len();
    let total_planes = num_colour + canvas.extra.len();
    let cells = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| DecodeError::out_of_range("canvas area", "F.2", u64::from(width)))?;
    guard.charge(cells.saturating_mul(8).saturating_mul(total_planes as u64))?;
    Ok(image_from_canvas(canvas.clone(), metadata))
}

/// **Decided by conformance (`animation_icos4d`, `animation_icos4d_5`) — what a
/// cropped frame leaves outside its rectangle (F.2).**
///
/// F.2 says a cropped frame "updates the rectangle of the image" bounded by
/// `(x0, y0)` and `width x height`, and that a blend's "previous sample" is
/// the sample "in the source frame, which is the frame that was previously
/// stored in `Reference[source]`".
///
/// * `false` (shipped, proved by `animation_icos4d` and `animation_icos4d_5`):
///   `Reference[source]` shows through outside the rectangle, per channel
///   group — the frame is composited over the whole canvas from
///   `Reference[source]` with the crop masking which samples the new frame
///   contributes. In `animation_icos4d`, frame 0 is not saved to any reference
///   slot (`can_reference == false`) and frames 1..47 are cropped frames with
///   `source == 1` (an empty zeroed slot); the conformance reference requires
///   all samples outside the crop rectangle to come from `Reference[1]`
///   (zeroes), not from frame 0's running composite.
/// * `true`: the running composite is left untouched outside the rectangle,
///   which disagrees with `animation_icos4d` frame 1 by peak 0.979.
pub const CROP_LEAVES_RUNNING_IMAGE_OUTSIDE: bool = false;

/// F.2's compositing of one frame onto the canvas (Tables F.7 and F.8).
///
/// Every channel group has its own rule, and — because `source` is part of
/// [`BlendingInfo`] — its own source buffer: the colour channels blend against
/// `Reference[blending_info.source]` and extra channel `i` against
/// `Reference[ec_blending_info[i].source]`. A slot no frame has written is
/// "assumed to have all sample values set to zeroes".
///
/// # Cropped frames
///
/// The canvas is always `image_width x image_height`; `frame` is the frame's
/// own rectangle, which for `have_crop` sits at `(header.x0, header.y0)` and
/// may be any size, including one that hangs off any edge. F.2: "if `x0` or
/// `y0` is negative, or the frame extends beyond the right or bottom edge of
/// the image, only the intersection of the frame with the image is updated
/// and contributes to the decoded image." So the loops below run over that
/// intersection, and everything outside it comes from `running` — see
/// [`CROP_LEAVES_RUNNING_IMAGE_OUTSIDE`].
///
/// A frame without a crop covers the canvas exactly, the intersection is the
/// whole canvas, and `running` never shows through.
///
/// # Errors
///
/// [`DecodeError::Unsupported`] if a rule names an alpha channel the image
/// does not have, and any allocation rejection.
#[expect(
    clippy::too_many_arguments,
    reason = "the crop rectangle, the canvas size, the four reference slots \
              and the running image are all genuinely independent inputs"
)]
fn composite_frame(
    frame: &Canvas,
    header: &FrameHeader,
    metadata: &ImageMetadata,
    canvases: &CanvasSlots,
    running: Option<&Canvas>,
    image_width: u32,
    image_height: u32,
    guard: &mut AllocGuard,
) -> Result<Canvas> {
    let (width, height) = (image_width, image_height);
    let num_colour = frame.colour.len();
    let num_extra = frame.extra.len();
    let cells = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| DecodeError::out_of_range("frame area", "F.2", u64::from(width)))?;
    guard.charge(cells * 4 * (num_colour + num_extra) as u64)?;

    let empty = Canvas::zeros(width, height, num_colour, num_extra);
    let source_of = |slot: u32| -> &Canvas {
        canvases
            .get(usize::try_from(slot).unwrap_or(usize::MAX))
            .and_then(Option::as_ref)
            .unwrap_or(&empty)
    };

    // Table F.8's alpha terms: `alpha_channel` indexes the *extra* channels,
    // and D.3.6's `alpha_associated` on that channel decides between the
    // premultiplied and the unassociated form of `kBlend`.
    let alpha_context = |info: &BlendingInfo, is_alpha_itself: bool| -> Result<BlendContext> {
        let index = usize::try_from(info.alpha_channel).unwrap_or(usize::MAX);
        if info.mode.uses_alpha_channel() && index >= num_extra {
            return Err(unsupported(
                "a blend mode naming an alpha channel the image does not have",
                "18181-1 F.2",
            ));
        }
        Ok(BlendContext {
            info: *info,
            alpha_associated: metadata
                .ec_info
                .get(index)
                .is_some_and(|ec| ec.alpha_associated),
            is_alpha_itself,
        })
    };

    // F.2's intersection of the frame rectangle with the image, in canvas
    // coordinates. `x0`/`y0` are `UnpackSigned` values and legitimately
    // negative, so the arithmetic is done in `i64` and only the clamped
    // result is narrowed.
    let (x0, y0) = if header.have_crop {
        (i64::from(header.x0), i64::from(header.y0))
    } else {
        (0, 0)
    };
    let rect = CropRect::intersect(x0, y0, frame.width, frame.height, width, height);

    // The frame covering the canvas is the common case; nothing of `running`
    // can survive it, so do not pay for the copy.
    let mut out = if !CROP_LEAVES_RUNNING_IMAGE_OUTSIDE || rect.covers(width, height) {
        Canvas::zeros(width, height, num_colour, num_extra)
    } else {
        running.map_or_else(
            || Canvas::zeros(width, height, num_colour, num_extra),
            Canvas::clone,
        )
    };
    // A running image from an earlier frame must have the canvas shape; a
    // mismatch would silently misindex, so fall back to zeroes instead.
    if out.width != width
        || out.height != height
        || out.colour.len() != num_colour
        || out.extra.len() != num_extra
    {
        out = Canvas::zeros(width, height, num_colour, num_extra);
    }
    if !CROP_LEAVES_RUNNING_IMAGE_OUTSIDE {
        // The alternative reading: `Reference[source]` shows through outside
        // the rectangle, per channel group.
        for c in 0..num_colour {
            let old = source_of(header.blending_info.source);
            copy_outside(&mut out.colour, c, old.colour.get(c), &rect, width, height);
        }
        for c in 0..num_extra {
            let info = header.ec_blending_info.get(c).copied().unwrap_or_default();
            let old = source_of(info.source);
            copy_outside(&mut out.extra, c, old.extra.get(c), &rect, width, height);
        }
    }

    for c in 0..num_colour {
        let ctx = alpha_context(&header.blending_info, false)?;
        let old = source_of(header.blending_info.source);
        let alpha = usize::try_from(ctx.info.alpha_channel).unwrap_or(usize::MAX);
        for y in rect.y_range() {
            for x in rect.x_range() {
                let (fx, fy) = rect.frame_coord(x, y);
                let new_sample = frame.colour_at(c, fx, fy);
                let old_sample = old.colour_at(c, x, y);
                let value = crate::frame::blend_sample(
                    &ctx,
                    old_sample,
                    new_sample,
                    old.extra_at(alpha, x, y),
                    frame.extra_at(alpha, fx, fy),
                );
                if let Some(slot) = out
                    .colour
                    .get_mut(c)
                    .and_then(|p| p.get_mut(y as usize * width as usize + x as usize))
                {
                    *slot = value;
                }
            }
        }
    }

    for c in 0..num_extra {
        let info = header.ec_blending_info.get(c).copied().unwrap_or_default();
        let is_alpha_itself = if ALPHA_SELF_RULE_IS_THE_NAMED_CHANNEL {
            usize::try_from(info.alpha_channel).unwrap_or(usize::MAX) == c
        } else {
            metadata.ec_info.get(c).is_some_and(|ec| {
                ec.channel_type == crate::headers::enums::ExtraChannelType::KAlpha
            })
        };
        let ctx = alpha_context(&info, is_alpha_itself)?;
        let old = source_of(info.source);
        let alpha = usize::try_from(info.alpha_channel).unwrap_or(usize::MAX);
        for y in rect.y_range() {
            for x in rect.x_range() {
                let (fx, fy) = rect.frame_coord(x, y);
                let new_sample = frame.extra_at(c, fx, fy);
                let old_sample = old.extra_at(c, x, y);
                let value = crate::frame::blend_sample(
                    &ctx,
                    old_sample,
                    new_sample,
                    old.extra_at(alpha, x, y),
                    frame.extra_at(alpha, fx, fy),
                );
                if let Some(slot) = out
                    .extra
                    .get_mut(c)
                    .and_then(|p| p.get_mut(y as usize * width as usize + x as usize))
                {
                    *slot = value;
                }
            }
        }
    }
    Ok(out)
}

/// The intersection of a frame rectangle with the canvas, in canvas
/// coordinates, plus the offset back to frame coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CropRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    /// Canvas x of the frame's own column 0, possibly negative.
    origin_x: i64,
    /// Canvas y of the frame's own row 0, possibly negative.
    origin_y: i64,
}

impl CropRect {
    /// F.2's "only the intersection of the frame with the image".
    fn intersect(
        x0: i64,
        y0: i64,
        frame_width: u32,
        frame_height: u32,
        canvas_width: u32,
        canvas_height: u32,
    ) -> Self {
        let clamp = |start: i64, extent: u32, bound: u32| -> (u32, u32) {
            let lo = start.max(0).min(i64::from(bound));
            let hi = start
                .saturating_add(i64::from(extent))
                .max(0)
                .min(i64::from(bound));
            // Both are in `0..=bound`, so the narrowing cannot fail.
            let lo = u32::try_from(lo).unwrap_or(0);
            let hi = u32::try_from(hi).unwrap_or(0);
            (lo, hi.saturating_sub(lo))
        };
        let (x, width) = clamp(x0, frame_width, canvas_width);
        let (y, height) = clamp(y0, frame_height, canvas_height);
        Self {
            x,
            y,
            width,
            height,
            origin_x: x0,
            origin_y: y0,
        }
    }

    /// Whether the rectangle is the whole canvas.
    const fn covers(&self, canvas_width: u32, canvas_height: u32) -> bool {
        self.x == 0 && self.y == 0 && self.width == canvas_width && self.height == canvas_height
    }

    fn x_range(&self) -> std::ops::Range<u32> {
        self.x..self.x.saturating_add(self.width)
    }

    fn y_range(&self) -> std::ops::Range<u32> {
        self.y..self.y.saturating_add(self.height)
    }

    /// Canvas coordinate to the frame's own coordinate.
    ///
    /// Only called for coordinates inside the intersection, where the result
    /// is non-negative and inside the frame by construction.
    fn frame_coord(&self, x: u32, y: u32) -> (u32, u32) {
        let fx = i64::from(x) - self.origin_x;
        let fy = i64::from(y) - self.origin_y;
        (
            u32::try_from(fx).unwrap_or(u32::MAX),
            u32::try_from(fy).unwrap_or(u32::MAX),
        )
    }
}

/// Copies `src` into `dst[index]` everywhere outside `rect`.
///
/// Only reachable under the `false` arm of
/// [`CROP_LEAVES_RUNNING_IMAGE_OUTSIDE`].
fn copy_outside(
    dst: &mut [Vec<f32>],
    index: usize,
    src: Option<&Vec<f32>>,
    rect: &CropRect,
    width: u32,
    height: u32,
) {
    let Some(plane) = dst.get_mut(index) else {
        return;
    };
    for y in 0..height {
        for x in 0..width {
            if rect.x_range().contains(&x) && rect.y_range().contains(&y) {
                continue;
            }
            let offset = y as usize * width as usize + x as usize;
            let value = src.and_then(|p| p.get(offset)).copied().unwrap_or(0.0);
            if let Some(slot) = plane.get_mut(offset) {
                *slot = value;
            }
        }
    }
}

/// The byte range of TOC section `index`.
fn section_slice<'a>(
    codestream: &'a [u8],
    base: usize,
    toc: &Toc,
    index: usize,
) -> Result<&'a [u8]> {
    let offset = toc
        .offset_of(index)
        .ok_or_else(|| unsupported("a TOC section index past the table", "18181-1 F.3.3"))?;
    // F.3.3 permutes the *offsets*, so the size of conceptual section `index`
    // is the entry the permutation maps it to.
    let entry_index = match &toc.permutation {
        Some(p) => p
            .get(index)
            .and_then(|&target| usize::try_from(target).ok())
            .unwrap_or(index),
        None => index,
    };
    let size = toc.entries.get(entry_index).copied().unwrap_or(0);
    let start = base
        .checked_add(usize::try_from(offset).unwrap_or(usize::MAX))
        .ok_or_else(|| unsupported("a section offset past the codestream", "18181-1 F.3.3"))?;
    let end = start
        .checked_add(usize::try_from(size).unwrap_or(usize::MAX))
        .unwrap_or(codestream.len())
        .min(codestream.len());
    codestream
        .get(start..end)
        .ok_or_else(|| unsupported("a section that overruns the codestream", "18181-1 F.3.3"))
}

/// The initial modular channel list of G.1.3.
fn initial_channels(
    header: &FrameHeader,
    metadata: &ImageMetadata,
    geometry: &FrameGeometry,
) -> Result<(Vec<ChannelSpec>, usize)> {
    let (width, height) = (geometry.width(), geometry.height());
    let mut specs = Vec::new();

    // G.1.3: num_channels = num_extra, plus 1 or 3 for kModular.
    let num_colour = if header.encoding == Encoding::Modular {
        if !header.do_ycbcr && !metadata.xyb_encoded && metadata.colour_encoding.is_grey() {
            1
        } else {
            3
        }
    } else {
        0
    };
    for _ in 0..num_colour {
        specs.push(ChannelSpec::new(width, height));
    }

    // "Then the extra channels (if any) ... in ascending order of index",
    // each at its own subsampling of the frame grid (see `ec_frame_shift`).
    for index in 0..metadata.ec_info.len() {
        let shift = ec_frame_shift(header, metadata, index)?;
        specs.push(ChannelSpec::with_shifts(
            shifted_ceil(width, shift),
            shifted_ceil(height, shift),
            // H.1: extra channels start at their channel shift value.
            shift as i32,
            shift as i32,
        ));
    }
    Ok((specs, num_colour))
}

/// **Flip point — whether `ec_upsampling` shrinks the modular channel (F.2).**
///
/// G.1.3 sizes extra channels as `ceil(width / (1 << dim_shift))` and never
/// mentions `ec_upsampling`. F.2 says the opposite in two places: the
/// subsampling of an extra channel "is cumulative with the subsampling implied
/// by `dim_shift`", and its worked example spells the consequence out — with
/// 256x256 groups and an alpha channel at `ec_upsampling == 4`, "the groups
/// consist of 256x256 Y samples, 128x128 Cb and Cr samples, and 64x64 alpha
/// samples, which all correspond to the same image region".
///
/// L.4 settles it: it upsamples extra channel `n` by
/// `ec_upsampling[n] << dim_shift[n]` to reach the *image* size, which only
/// lands on the image size if the stored channel is `ceil(image / that)`.
/// G.1.3's sentence is the incomplete one.
///
/// `true` (shipped): cumulative — the channel's shift relative to the frame
/// grid is `log2(ec_upsampling[n]) + dim_shift[n] - log2(upsampling)`.
/// `false`: G.1.3 literally — the shift is `dim_shift[n]` alone.
///
/// **Settled by fixture, not by argument.** The two readings coincide exactly
/// whenever `ec_upsampling[n] == upsampling`, which is every conformance case
/// available — `upsampling`/`upsampling_5` has `upsampling == 4` with
/// `ec_upsampling == [4]`, and every other case has both equal to 1. So the
/// discriminating streams were made: handmade fixture 94 (`upsampling == 1`,
/// `ec_upsampling == [4]`) and fixture 95 (`2` and `[8]`), both from
/// `cjxl --resampling=… --ec_resampling=…`. Under `false`, fixture 94 reads
/// its 16x16 alpha channel as 64x64 and the modular sub-bitstream runs off its
/// end — `OutOfBounds { bit_pos: 13579, requested_bits: 16 }`. Under `true`
/// both grade at peak 5.4e-5 against `djxl`. This is not a size-only
/// disagreement: the wrong reading desynchronises the entropy stream.
///
/// F.2 additionally *requires* equality whenever a patch blends with alpha
/// (K.1, Table K.1's closing paragraph), which is why the patch corpus cases
/// cannot discriminate it either.
pub const EC_DIMS_INCLUDE_EC_UPSAMPLING: bool = true;

/// Extra channel `index`'s subsampling shift relative to the **frame** grid.
///
/// The frame grid is already `ceil(image / upsampling)` (F.1), and the extra
/// channel is stored at `ceil(image / (ec_upsampling[i] << dim_shift))`
/// (F.2, L.4) — so the shift the modular layer sees is the difference. F.2
/// guarantees it is non-negative: "if `upsampling > 1`, then for all extra
/// channels, `(ec_upsampling[i] << ec_info[i].dim_shift) >= upsampling`".
fn ec_frame_shift(header: &FrameHeader, metadata: &ImageMetadata, index: usize) -> Result<u32> {
    let info = metadata
        .ec_info
        .get(index)
        .ok_or_else(|| DecodeError::out_of_range("extra channel index", "D.3.6", index as u64))?;
    if info.dim_shift > 30 {
        return Err(DecodeError::out_of_range(
            "dim_shift",
            "D.3.6",
            u64::from(info.dim_shift),
        ));
    }
    if !EC_DIMS_INCLUDE_EC_UPSAMPLING {
        return Ok(info.dim_shift);
    }
    let total = ec_total_upsampling(header, metadata, index)?;
    let frame_shift = header.upsampling.trailing_zeros();
    total
        .trailing_zeros()
        .checked_sub(frame_shift)
        .ok_or_else(|| {
            // F.2's `>= upsampling` constraint, violated.
            DecodeError::out_of_range(
                "ec_upsampling << dim_shift against upsampling",
                "F.2",
                u64::from(total),
            )
        })
}

/// `ec_upsampling[index] << ec_info[index].dim_shift` — L.4's factor `f`.
///
/// This is the factor relative to the **image**, not to the frame: it is what
/// L.4 upsamples the decoded channel by, and F.2 caps it at 64.
fn ec_total_upsampling(
    header: &FrameHeader,
    metadata: &ImageMetadata,
    index: usize,
) -> Result<u32> {
    let info = metadata
        .ec_info
        .get(index)
        .ok_or_else(|| DecodeError::out_of_range("extra channel index", "D.3.6", index as u64))?;
    let ec_upsampling = header.ec_upsampling.get(index).copied().unwrap_or(1);
    if !matches!(ec_upsampling, 1 | 2 | 4 | 8) {
        return Err(DecodeError::out_of_range(
            "ec_upsampling",
            "F.2",
            u64::from(ec_upsampling),
        ));
    }
    let total = ec_upsampling
        .checked_shl(info.dim_shift)
        .filter(|t| *t <= crate::frame::upsampling::MAX_TOTAL)
        .ok_or_else(|| {
            DecodeError::out_of_range(
                "ec_upsampling << dim_shift",
                "F.2",
                u64::from(info.dim_shift),
            )
        })?;
    Ok(total)
}

/// `ceil(value / (1 << shift))`.
const fn shifted_ceil(value: u32, shift: u32) -> u32 {
    if shift >= 32 {
        return 0;
    }
    let step = 1u32 << shift;
    value.div_ceil(step)
}

/// Rejects the frame constructs no encoding supports yet.
///
/// Split from the per-encoding checks so that a construct is rejected in
/// exactly one place: everything here is orthogonal to `encoding`.
fn check_supported_common(_header: &FrameHeader) -> Result<()> {
    Ok(())
}

/// Rejects every frame construct outside the modular scope of this slice.
fn check_supported_modular(
    header: &FrameHeader,
    metadata: &ImageMetadata,
    purpose: FramePurpose,
) -> Result<()> {
    check_supported_common(header)?;
    if header.flags.splines() && (purpose != FramePurpose::Displayed || !metadata.xyb_encoded) {
        return Err(unsupported(
            "splines in a non-XYB or non-displayed kModular frame",
            "18181-1 K.4",
        ));
    }
    if header.do_ycbcr && header.jpeg_upsampling != [0, 0, 0] {
        return Err(unsupported(
            "chroma subsampling in a kModular frame",
            "18181-1 J.2",
        ));
    }
    check_supported_extra_channels(header, metadata)?;
    if header.flags.use_lf_frame() {
        // G.2.2's substitution is defined against the `LF coefficients` row of
        // Table G.3, which only exists for `encoding == kVarDCT`. A kModular
        // frame has no LF coefficients to replace.
        return Err(unsupported(
            "kUseLfFrame in a kModular frame",
            "18181-1 G.2.2",
        ));
    }
    if header.flags.patches() && purpose != FramePurpose::Displayed {
        // K.3.1's dictionary is the first bundle of LfGlobal for every
        // encoding — `decode_modular_frame` always reads it when the flag is
        // set (a bit-position requirement, not only a feature gate) — but
        // K.3.2 blending is only wired for a *displayed* kModular frame
        // (`modular_displayed_pipeline`); a kModular frame that is itself an
        // LF frame or a reference blending its own patches is untested.
        return Err(unsupported(
            "patches in a non-displayed kModular frame",
            "18181-1 K.3",
        ));
    }
    if header.flags.noise() {
        // K.5.1's LUT is the third bundle of LfGlobal for every encoding (a
        // bit-position guard, like patches above), and K.5.2 modulates the
        // XYB X/Y/B samples the kVarDCT float pipeline has and a kModular
        // frame's raw integers do not.
        return Err(unsupported(
            "noise synthesis in a kModular frame",
            "18181-1 K.5",
        ));
    }
    if metadata.xyb_encoded
        && purpose == FramePurpose::Displayed
        && metadata.colour_encoding.is_grey()
    {
        // L.2.2's kModular pre-step (`modular_displayed_pipeline`) needs all
        // three X/Y/B channels; `xyb_encoded` implies three colour channels
        // in every available stream, but nothing rules out a greyscale one.
        return Err(unsupported(
            "a greyscale xyb_encoded kModular displayed frame",
            "18181-1 L.2",
        ));
    }
    Ok(())
}

/// Rejects every frame construct outside the `kVarDCT` scope.
fn check_supported_vardct(header: &FrameHeader, metadata: &ImageMetadata) -> Result<()> {
    check_supported_common(header)?;
    // L.1 allows three VarDCT colour encodings:
    //   1. `xyb_encoded == true` (inverse XYB per L.2),
    //   2. `!xyb_encoded && do_ycbcr` (YCbCr -> RGB per L.3),
    //   3. `!xyb_encoded && !do_ycbcr` (direct 3-component RGB in `metadata.colour_encoding`,
    //      such as Adobe RGB JPEGs recompressed into VarDCT).
    check_supported_extra_channels(header, metadata)?;
    Ok(())
}

/// Interprets one Modular-decoded integer sample per 18181-1 D.3.5 `BitDepth`.
///
/// For `float_sample == false`, divides by `(1 << bits_per_sample) - 1`.
/// For `float_sample == true`, interprets the low `bits_per_sample` bits as an
/// ISO/IEC 60559 floating-point bit pattern with 1 sign bit, `exp_bits`
/// exponent bits (bias `(1 << (exp_bits - 1)) - 1`), and
/// `mantissa_bits = bits_per_sample - exp_bits - 1` mantissa bits.
fn decode_modular_sample(sample: i32, bit_depth: crate::headers::bit_depth::BitDepth) -> f32 {
    let bits_per_sample = bit_depth.bits_per_sample();
    if !bit_depth.is_float() {
        let max = if bits_per_sample >= 32 {
            f32::from(u16::MAX)
        } else {
            ((1u32 << bits_per_sample) - 1) as f32
        };
        return sample as f32 / max;
    }
    let exp_bits = bit_depth.exp_bits();
    if bits_per_sample == 32 && exp_bits == 8 {
        return f32::from_bits(sample as u32);
    }
    let raw = sample as u32;
    let mantissa_bits = bits_per_sample.saturating_sub(exp_bits + 1);
    let sign = (raw >> (bits_per_sample.saturating_sub(1))) & 1;
    let exp_mask = (1u32 << exp_bits) - 1;
    let mant_mask = (1u32 << mantissa_bits) - 1;
    let exp = (raw >> mantissa_bits) & exp_mask;
    let mant = raw & mant_mask;
    let bias = (1u32 << (exp_bits.saturating_sub(1))) - 1;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let val = (mant as f32) * 2.0f32.powi(1 - bias as i32 - mantissa_bits as i32);
        return if sign != 0 { -val } else { val };
    }
    if exp == exp_mask {
        let f32_mant = mant << (23u32.saturating_sub(mantissa_bits));
        return f32::from_bits((sign << 31) | (0xFF << 23) | f32_mant);
    }
    let f32_exp = exp.wrapping_add(127).wrapping_sub(bias) & 0xFF;
    let f32_mant = mant << (23u32.saturating_sub(mantissa_bits));
    f32::from_bits((sign << 31) | (f32_exp << 23) | f32_mant)
}

/// Rejects the extra-channel shapes no encoding renders yet.
///
/// D.3.6's `dim_shift` and F.2's `ec_upsampling` make a channel smaller than
/// the frame; K.1 and L.4 restore it with K.2's non-separable upsampling,
/// which [`crate::frame::upsampling`] implements. What is validated here is
/// only that the cumulative factor is one K.2 can express.
fn check_supported_extra_channels(header: &FrameHeader, metadata: &ImageMetadata) -> Result<()> {
    for (index, _info) in metadata.ec_info.iter().enumerate() {
        // Rejects a factor outside {1, 2, ..., 64} and F.2's
        // `>= upsampling` constraint.
        ec_frame_shift(header, metadata, index)?;
    }
    Ok(())
}

/// Decodes one normal frame's sections into planes, dispatching on its
/// encoding, and optionally captures its pre-colour-transform
/// [`ReferenceFrame`] when `capture_pre_ct` (`can_reference && save_before_ct`)
/// is set.
#[expect(
    clippy::too_many_arguments,
    reason = "frame-layer inputs for both encodings plus optional pre-CT capture"
)]
fn decode_frame_with_ref(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    references: &ReferenceSlots,
    lf_frames: &LfFrameSlots,
    frame_seed: NoiseFrameSeed,
    capture_pre_ct: bool,
    limits: &Limits,
    guard: &mut AllocGuard,
) -> Result<(DecodedImage, Option<ReferenceFrame>)> {
    if header.encoding == Encoding::VarDct {
        return decode_vardct_frame(
            codestream,
            base,
            toc,
            geometry,
            header,
            headers,
            references,
            lf_frames,
            frame_seed,
            capture_pre_ct,
            guard,
        );
    }
    let (image, lf_dequant, patches, splines) = decode_modular_frame(
        codestream,
        base,
        toc,
        geometry,
        header,
        headers,
        FramePurpose::Displayed,
        limits,
        guard,
    )?;
    let needs_ec_upsample = header.ec_upsampling.iter().any(|&f| f != 1)
        || headers
            .metadata
            .ec_info
            .iter()
            .any(|info| info.dim_shift != 0);
    let has_restoration = header.restoration_filter.gab || header.restoration_filter.epf.iters > 0;
    let has_float = headers.metadata.bit_depth.is_float()
        || headers
            .metadata
            .ec_info
            .iter()
            .any(|info| info.bit_depth.is_float());
    if !header.flags.patches()
        && !header.flags.splines()
        && !headers.metadata.xyb_encoded
        && !header.do_ycbcr
        && header.upsampling == 1
        && !needs_ec_upsample
        && !has_restoration
    {
        let pre_ct = if capture_pre_ct {
            Some(reference_from_modular(
                &image,
                &lf_dequant,
                &headers.metadata,
                header,
            )?)
        } else {
            None
        };
        if has_float {
            let mut image = image;
            let num_colour = image.num_colour_channels;
            let float_planes = image
                .planes
                .iter()
                .enumerate()
                .map(|(i, plane)| {
                    let bd = if i < num_colour {
                        headers.metadata.bit_depth
                    } else {
                        headers
                            .metadata
                            .ec_info
                            .get(i - num_colour)
                            .map_or(headers.metadata.bit_depth, |info| info.bit_depth)
                    };
                    FloatPlane {
                        width: plane.width,
                        height: plane.height,
                        samples: plane
                            .samples
                            .iter()
                            .map(|&v| decode_modular_sample(v, bd))
                            .collect(),
                    }
                })
                .collect();
            image.float_planes = Some(float_planes);
            return Ok((image, pre_ct));
        }
        // The ordinary lossless-modular path: no float stage needed, no
        // rounding introduced. Unchanged from before this wave.
        return Ok((image, pre_ct));
    }
    modular_displayed_pipeline(
        image,
        &lf_dequant,
        &patches,
        &splines,
        header,
        &headers.metadata,
        references,
        geometry,
        capture_pre_ct,
        guard,
    )
}

/// L.2.2's `kModular` pre-step (when `xyb_encoded`) and/or K.3.2 patch
/// blending, for a **displayed** `kModular` frame — the two gaps `bicycles`
/// (XYB, no patches) and `patches_lossless` (patches, non-XYB) each exercise
/// one half of.
///
/// Unlike the `kVarDCT` tail this never runs Annex J (`gab`/`epf` are
/// refused if signalled — see the call site's guard) or K.2 upsampling
/// (`check_supported_modular` refuses `upsampling != 1`), so the only
/// Annex K/L stages are patches and, when `xyb_encoded`, the inverse XYB
/// transform and transfer function. A non-`xyb_encoded` frame stays in the
/// signalled colour encoding per L.1 — no colour transform at all, only the
/// patch blend.
///
/// # Errors
///
/// [`DecodeError::Unsupported`] for a non-three-channel colour image (L.2.2's
/// pre-step needs X/Y/B; nothing available exercises patches on a greyscale
/// kModular frame either) or for a signalled restoration filter (Annex J is
/// not wired for this path — every available stream has both off).
#[expect(
    clippy::too_many_arguments,
    reason = "the same frame-layer inputs decode_frame takes"
)]
fn modular_displayed_pipeline(
    image: DecodedImage,
    lf_dequant: &crate::vardct::quantizer::LfChannelDequantization,
    patches: &crate::frame::patches::PatchDictionary,
    splines: &jpxl_core::splines::SplinesBundle,
    header: &FrameHeader,
    metadata: &ImageMetadata,
    references: &ReferenceSlots,
    geometry: &FrameGeometry,
    capture_pre_ct: bool,
    guard: &mut AllocGuard,
) -> Result<(DecodedImage, Option<ReferenceFrame>)> {
    use crate::vardct::render;

    if image.num_colour_channels != 3
        && (metadata.xyb_encoded
            || header.do_ycbcr
            || header.flags.patches()
            || header.flags.splines())
    {
        return Err(unsupported(
            "a non-RGB displayed kModular frame with xyb_encoded, do_YCbCr, patches, or splines",
            "18181-1 L.2",
        ));
    }
    let (width, height) = (image.width, image.height);
    let mut planes = render::ColourPlanes::zeros(width, height, guard)?;
    planes.planes = if metadata.xyb_encoded {
        xyb_from_modular(&image, lf_dequant, metadata)?
    } else if image.num_colour_channels == 1 {
        let plane = image
            .planes
            .first()
            .ok_or_else(|| unsupported("a missing colour plane", "18181-1 L.1"))?;
        let grey: Vec<f32> = plane
            .samples
            .iter()
            .map(|&v| decode_modular_sample(v, metadata.bit_depth))
            .collect();
        [grey.clone(), grey.clone(), grey]
    } else if metadata.bit_depth.is_float() {
        let mut out: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (c, dst) in out.iter_mut().enumerate() {
            let plane = image
                .planes
                .get(c)
                .ok_or_else(|| unsupported("a missing colour plane", "18181-1 L.1"))?;
            *dst = plane
                .samples
                .iter()
                .map(|&v| decode_modular_sample(v, metadata.bit_depth))
                .collect();
        }
        out
    } else {
        // L.1 / L.3: non-XYB modular colour samples are interpreted per BitDepth
        // directly (R, G, B or Cb, Y, Cr).
        normalized_rgb_planes(&image, "18181-1 L.1")?
    };

    // Annex J restoration filters (Gaborish + EPF) run at stored frame size
    // before K.2 upsampling (18181-1 Clause 4, J.3, J.4.1).
    let filter = &header.restoration_filter;
    if filter.gab || filter.epf.iters > 0 {
        let mut sigma = render::SigmaPlanes::zeros(width, height, guard)?;
        if filter.epf.iters > 0 {
            let s = filter.epf.sigma_for_modular;
            sigma.sigma.fill(s);
            sigma.varblock_sigma.fill(s);
        }
        render::apply_restoration(&mut planes, filter, &sigma)?;
    }

    let weights = upsampling_weights(metadata);
    upsample_colour(&mut planes, geometry, &weights, guard)?;

    let (out_width, out_height) = (geometry.upsampled_width(), geometry.upsampled_height());
    let num_extra = metadata.num_extra();
    let mut extra =
        crate::vardct::render::ExtraPlanes::zeros(out_width, out_height, num_extra, guard)?;
    let target = PlaneDims::new(out_width as usize, out_height as usize);
    for (c, plane) in image
        .planes
        .iter()
        .skip(image.num_colour_channels)
        .take(num_extra)
        .enumerate()
    {
        let bd = metadata
            .ec_info
            .get(c)
            .map_or(metadata.bit_depth, |info| info.bit_depth);
        let src_dims = PlaneDims::new(plane.width as usize, plane.height as usize);
        let samples: Vec<f32> = plane
            .samples
            .iter()
            .map(|&v| decode_modular_sample(v, bd))
            .collect();
        let factor = ec_total_upsampling(header, metadata, c)?;
        let upsampled =
            crate::frame::upsample_plane(&samples, src_dims, factor, target, &weights, guard)?;
        if let Some(dst) = extra.planes.get_mut(c) {
            dst.copy_from_slice(&upsampled);
        }
    }

    if header.flags.patches() {
        render::apply_patches(&mut planes, &mut extra, patches, references)?;
    }
    if header.flags.splines() {
        render::apply_splines(
            &mut planes,
            splines,
            &crate::vardct::quantizer::LfChannelCorrelation::default(),
        )?;
    }

    let pre_ct = if capture_pre_ct {
        Some(ReferenceFrame {
            origin_x: if header.have_crop { header.x0 } else { 0 },
            origin_y: if header.have_crop { header.y0 } else { 0 },
            width: planes.width,
            height: planes.height,
            planes: planes.planes.clone(),
            extra: extra.planes.clone(),
        })
    } else {
        None
    };

    if header.do_ycbcr {
        render::ycbcr_to_rgb(&mut planes);
    } else if metadata.xyb_encoded {
        render::to_linear_srgb(&mut planes, &opsin_inverse(metadata));
        apply_transfer_function(&mut planes, metadata)?;
    }

    Ok((assemble_float(planes, extra, metadata, geometry)?, pre_ct))
}

/// Why a frame is being decoded, which is what decides how strict the
/// feature checks are.
///
/// A `kReferenceOnly` frame is never displayed: it is read back by K.3
/// patches or by a later frame's blending, in the colour space *before* the
/// inverse colour transform. That makes two constructs harmless for it which
/// are real work for a displayed frame — a crop, because the reference simply
/// occupies that rectangle of the canvas, and `xyb_encoded`, because L.2 is
/// exactly the step a reference is stored ahead of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FramePurpose {
    /// The frame the file decodes to.
    Displayed,
    /// A `kReferenceOnly` frame headed for a `save_as_reference` slot.
    Reference,
    /// A `kLFFrame` headed for an `LFFrame[]` slot. Like a reference frame it
    /// is stored before the inverse colour transform (F.2 fixes
    /// `save_before_ct` for it), so the same relaxations apply.
    LfFrame,
}

/// Decodes a `kLFFrame` into an [`LfFrame`] slot (18181-1 F.2, G.2.2).
///
/// A `kLFFrame` is a `kModular` frame whose dimensions F.1 has already divided
/// by `1 << (3 * lf_level)`, so at `lf_level = 1` it is exactly the consuming
/// frame's 8x8-block grid. Its samples stand in for what G.2.2 and I.5.2 would
/// have produced, which is why they go through L.2.2's `kModular` pre-step
/// here — see [`LF_FRAME_IS_XYB_PRESTEP`].
///
/// # Errors
///
/// As [`decode_modular_frame`], plus [`DecodeError::Unsupported`] for a
/// `kVarDCT` LF frame (no available encoder emits one) and for a non-XYB or
/// greyscale one, which L.2.2's pre-step is not defined for.
#[expect(
    clippy::too_many_arguments,
    reason = "the same frame-layer inputs decode_frame takes"
)]
fn decode_lf_frame(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    limits: &Limits,
    guard: &mut AllocGuard,
) -> Result<LfFrame> {
    if header.encoding == Encoding::VarDct {
        return Err(unsupported("a kVarDCT LF frame", "18181-1 F.2"));
    }
    let (image, lf_dequant, _patches, _splines) = decode_modular_frame(
        codestream,
        base,
        toc,
        geometry,
        header,
        headers,
        FramePurpose::LfFrame,
        limits,
        guard,
    )?;
    let planes = if LF_FRAME_IS_XYB_PRESTEP {
        xyb_from_modular(&image, &lf_dequant, &headers.metadata)?
    } else {
        raw_planes_as_float(&image)?
    };
    Ok(LfFrame {
        width: image.width,
        height: image.height,
        planes,
    })
}

/// The decoded modular planes as `f32`, with no L.2.2 pre-step — the `false`
/// arm of [`LF_FRAME_IS_XYB_PRESTEP`].
fn raw_planes_as_float(image: &DecodedImage) -> Result<[Vec<f32>; 3]> {
    if image.num_colour_channels != 3 {
        return Err(unsupported(
            "a greyscale LF frame in an XYB image",
            "18181-1 L.2.2",
        ));
    }
    let plane = |i: usize| -> Vec<f32> {
        image
            .planes
            .get(i)
            .map(|p| p.samples.iter().map(|&v| v as f32).collect())
            .unwrap_or_default()
    };
    Ok([plane(1), plane(0), plane(2)])
}

/// L.2.2's `kModular` pre-step over a whole decoded modular frame.
///
/// The clause names the first three channels **y', x', B'** — channel 0 is
/// luma, not X — the same Y, X, B ordering `LfQuant` uses (G.2.2). Reading
/// them as X, Y, B swaps the two chroma-carrying planes. The result is in
/// Table I.1's `X, Y, B` numbering.
fn xyb_from_modular(
    image: &DecodedImage,
    lf_dequant: &crate::vardct::quantizer::LfChannelDequantization,
    metadata: &ImageMetadata,
) -> Result<[Vec<f32>; 3]> {
    if !metadata.xyb_encoded {
        // A non-XYB image needs no pre-step: the samples are already in the
        // space the consumer names. Nothing available exercises it, and
        // guessing the scale is worse than refusing.
        return Err(unsupported(
            "a stored frame in a non-XYB image",
            "18181-1 L.2.2",
        ));
    }
    if image.num_colour_channels != 3 {
        return Err(unsupported(
            "a greyscale stored frame in an XYB image",
            "18181-1 L.2.2",
        ));
    }
    let [m_x, m_y, m_b] = lf_dequant.unscaled();
    let cells = image.width as usize * image.height as usize;
    let mut planes = [
        vec![0.0f32; cells],
        vec![0.0f32; cells],
        vec![0.0f32; cells],
    ];
    for y in 0..image.height {
        for x in 0..image.width {
            let idx = y as usize * image.width as usize + x as usize;
            let y_prime = image.planes.first().map_or(0, |p| p.get(x, y)) as f32;
            let x_prime = image.planes.get(1).map_or(0, |p| p.get(x, y)) as f32;
            let b_prime = image.planes.get(2).map_or(0, |p| p.get(x, y)) as f32;
            if let Some(slot) = planes.first_mut().and_then(|p| p.get_mut(idx)) {
                *slot = x_prime * m_x;
            }
            if let Some(slot) = planes.get_mut(1).and_then(|p| p.get_mut(idx)) {
                *slot = y_prime * m_y;
            }
            if let Some(slot) = planes.get_mut(2).and_then(|p| p.get_mut(idx)) {
                *slot = (b_prime + y_prime) * m_b;
            }
        }
    }
    Ok(planes)
}

/// Decodes a `kReferenceOnly` frame into a [`ReferenceFrame`] (18181-1 F.2).
///
/// The stored samples are in the colour space *before* the inverse colour
/// transform, which is what K.3.2 blends in. For an `xyb_encoded` image and a
/// `kModular` reference frame — the shape every real encoder emits, and the
/// one `bike`/`bike_5`/`progressive` use — that means applying L.2.2's
/// `kModular` pre-step and stopping:
///
/// ```text
/// X = x' * m_x_lf_unscaled
/// Y = y' * m_y_lf_unscaled
/// B = (B' + Y') * m_b_lf_unscaled
/// ```
///
/// Note the channel order L.2.2 states for those "values in the first three
/// channels": **y', x', B'**. Channel 0 is luma, not X — the same Y, X, B
/// ordering `LfQuant` turned out to use (G.2.2). Reading them as X, Y, B
/// swaps the two chroma-carrying planes of every patch.
///
/// # Errors
///
/// As [`decode_modular_frame`], plus [`DecodeError::Unsupported`] for a
/// `kVarDCT` reference frame (no available stream emits one) and for extra
/// channels in a reference frame.
#[expect(
    clippy::too_many_arguments,
    reason = "the same frame-layer inputs decode_frame takes"
)]
fn decode_reference_frame(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    limits: &Limits,
    guard: &mut AllocGuard,
) -> Result<ReferenceFrame> {
    if header.encoding != Encoding::VarDct {
        // The common case: a small kModular rectangle holding the patch atlas.
        let (image, lf_dequant, _patches, _splines) = decode_modular_frame(
            codestream,
            base,
            toc,
            geometry,
            header,
            headers,
            FramePurpose::Reference,
            limits,
            guard,
        )?;
        return reference_from_modular(&image, &lf_dequant, &headers.metadata, header);
    }
    Err(unsupported("a kVarDCT reference frame", "18181-1 F.2"))
}

/// A decoded modular frame's first three colour channels, each scaled to
/// `[0, 1]` by its own `max_value()` — L.1's "not `xyb_encoded`" reading: no
/// colour transform at all, the samples stay in the signalled colour
/// encoding. Used where [`xyb_from_modular`]'s L.2.2 pre-step would run for
/// an `xyb_encoded` image (unlike that pre-step, there is no Y/X/B channel
/// swap here — a non-XYB modular frame's channels are already R, G, B in
/// order).
fn normalized_rgb_planes(image: &DecodedImage, clause: &'static str) -> Result<[Vec<f32>; 3]> {
    if image.num_colour_channels != 3 {
        return Err(unsupported("a non-RGB modular frame", clause));
    }
    let mut out: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (c, dst) in out.iter_mut().enumerate() {
        let plane = image
            .planes
            .get(c)
            .ok_or_else(|| unsupported("a missing colour plane", clause))?;
        let max = plane.max_value() as f32;
        *dst = plane.samples.iter().map(|&v| v as f32 / max).collect();
    }
    Ok(out)
}

/// L.2.2's `kModular` pre-step (when `xyb_encoded`), or the identity scaling
/// above (when not), turning a decoded modular reference frame into the
/// planes K.3.2 blends.
fn reference_from_modular(
    image: &DecodedImage,
    lf_dequant: &crate::vardct::quantizer::LfChannelDequantization,
    metadata: &ImageMetadata,
    header: &FrameHeader,
) -> Result<ReferenceFrame> {
    let planes = if metadata.xyb_encoded {
        xyb_from_modular(image, lf_dequant, metadata)?
    } else {
        normalized_rgb_planes(image, "18181-1 K.3")?
    };
    // The extra channels of a reference frame are not colour and so take no
    // part in L.2.2's pre-step: G.4.2's interpretation by `ec_info[i].
    // bit_depth` is all of it, which puts them on the same `[0, 1]` scale the
    // consuming frame's own extra channels are on.
    let extra = image
        .planes
        .iter()
        .skip(image.num_colour_channels)
        .map(|plane| {
            let max = plane.max_value() as f32;
            plane.samples.iter().map(|&v| v as f32 / max).collect()
        })
        .collect();
    let (width, height) = (image.width, image.height);
    Ok(ReferenceFrame {
        origin_x: if header.have_crop { header.x0 } else { 0 },
        origin_y: if header.have_crop { header.y0 } else { 0 },
        width,
        height,
        planes,
        extra,
    })
}

/// Decodes one modular frame's sections into planes.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame layer genuinely needs all of this; a bundle struct \
              would only move the argument list somewhere less visible"
)]
fn decode_modular_frame(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    purpose: FramePurpose,
    limits: &Limits,
    guard: &mut AllocGuard,
) -> Result<(
    DecodedImage,
    crate::vardct::quantizer::LfChannelDequantization,
    crate::frame::patches::PatchDictionary,
    jpxl_core::splines::SplinesBundle,
)> {
    let metadata = &headers.metadata;
    check_supported_modular(header, metadata, purpose)?;

    let (specs, num_colour) = initial_channels(header, metadata, geometry)?;
    let group_dim = geometry.group_dim();

    let mut options = ModularOptions {
        stream_index: 0,
        bits_per_sample: metadata.bit_depth.bits_per_sample(),
        ..ModularOptions::level10()
    };

    // A single-section frame carries every structure consecutively in one bit
    // stream (F.3.1); otherwise each section is addressed from `base`.
    let single = geometry.is_single_section();
    let whole = section_slice(codestream, base, toc, 0)?;
    let mut single_reader = BitReader::new(whole);

    // ---- LfGlobal (G.1) --------------------------------------------------
    let (patches, splines, lf_dequant, global_tree, mut partial) = {
        let mut owned;
        let reader: &mut BitReader<'_> = if single {
            &mut single_reader
        } else {
            owned = BitReader::new(section_slice(codestream, base, toc, 0)?);
            &mut owned
        };

        // K.3.1 is the FIRST row of Table G.1 for every encoding —
        // `check_supported_modular` only lets the flag through for a
        // displayed frame, but the bundle itself must still be read whenever
        // it is set, same as the kVarDCT path.
        let patches = if header.flags.patches() {
            crate::frame::patches::read_patches(
                reader,
                metadata.num_extra(),
                geometry.upsampled_width(),
                geometry.upsampled_height(),
                crate::frame::patches::max_num_patches(
                    geometry.upsampled_width(),
                    geometry.upsampled_height(),
                ),
                guard,
            )?
        } else {
            crate::frame::patches::PatchDictionary::default()
        };
        let splines = if header.flags.splines() {
            crate::frame::splines::read_splines(
                reader,
                geometry.upsampled_width(),
                geometry.upsampled_height(),
                guard,
            )?
        } else {
            jpxl_core::splines::SplinesBundle::default()
        };

        // G.1.2 LfChannelDequantization is present for every encoding. Modular
        // mode never uses the weights, but the bits are still there, and the
        // typed reader is the one place their layout is asserted.
        let lf_dequant = crate::vardct::quantizer::read_lf_channel_dequantization(reader)?;

        // G.1.3 GlobalModular.
        let have_global_tree = reader.read_bool()?;
        let global_tree = if have_global_tree {
            Some(read_global_tree(reader, &options, guard)?)
        } else {
            None
        };
        let source = tree_source(global_tree.as_ref(), true);
        let partial = decode_sub_bitstream_partial(
            reader,
            &specs,
            &options,
            source,
            ChannelStop::GlobalModular { group_dim },
            guard,
        )?;
        (patches, splines, lf_dequant, global_tree, partial)
    };

    let first_undecoded = partial.first_undecoded();
    let nb_meta = partial.header().layout().nb_meta_channels;

    // ---- LfGroup sections (G.2.3) ---------------------------------------
    let num_lf_groups = geometry.num_lf_groups();
    for lf_index in 0..num_lf_groups {
        let rect = geometry
            .lf_group_rect(lf_index)
            .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
        let selected = lf_group_selection(&partial, first_undecoded);
        // H.4.1: ModularLfGroup streams are numbered 1 + num_lf_groups + index.
        options.stream_index = stream_index_of::modular_lf_group(geometry, lf_index)?;
        decode_group_section(
            codestream,
            base,
            toc,
            single.then_some(&mut single_reader),
            usize::try_from(1 + lf_index).unwrap_or(0),
            &mut partial,
            &selected,
            rect,
            global_tree.as_ref(),
            &options,
            guard,
        )?;
    }

    // ---- PassGroup sections (G.4.2) -------------------------------------
    let num_groups = geometry.num_groups();
    let pairs = header.passes.pairs_with_implicit_final();
    let mut maxshift = 3i32;
    let mut decoded_in_pass = vec![false; partial.channels().len()];
    for pass in 0..header.passes.num_passes {
        // G.4.2: minshift is log2(downsample[n]) when this pass is last_pass[n],
        // and maxshift otherwise (in which case the pass carries no modular
        // data at all).
        let minshift = pairs
            .iter()
            .find(|&&(_, last_pass)| last_pass == pass)
            .map_or(maxshift, |&(downsample, _)| {
                downsample.trailing_zeros() as i32
            });

        let selected = pass_group_selection(
            &partial,
            &PassSelection {
                first_undecoded,
                nb_meta,
                group_dim,
                minshift,
                maxshift,
            },
            &decoded_in_pass,
        );

        let mut sections = Vec::with_capacity(usize::try_from(num_groups).unwrap_or(0));
        for group in 0..num_groups {
            let rect = geometry
                .group_rect(group)
                .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
            // H.4.1: ModularGroup streams are numbered
            // 1 + 3 * num_lf_groups + 17 + num_groups * pass + group.
            let stream_index = stream_index_of::modular_group(geometry, u64::from(pass), group)?;
            let section = 2 + num_lf_groups + num_groups * u64::from(pass) + group;
            sections.push(GroupSection {
                rect,
                section: usize::try_from(section).unwrap_or(0),
                stream_index,
            });
        }
        if single || selected.is_empty() {
            for job in &sections {
                options.stream_index = job.stream_index;
                decode_group_section(
                    codestream,
                    base,
                    toc,
                    single.then_some(&mut single_reader),
                    job.section,
                    &mut partial,
                    &selected,
                    job.rect,
                    global_tree.as_ref(),
                    &options,
                    guard,
                )?;
            }
        } else {
            decode_group_sections_threaded(
                codestream,
                base,
                toc,
                &sections,
                &mut partial,
                &selected,
                global_tree.as_ref(),
                &options,
                guard,
            )?;
        }
        for &i in &selected {
            if let Some(slot) = decoded_in_pass.get_mut(i) {
                *slot = true;
            }
        }
        maxshift = minshift;
    }

    // ---- H.6 inverse transforms over the completed image -----------------
    options.stream_index = 0;
    let image = partial.into_image(&options, guard)?;
    let assembled = assemble(
        image.into_channels(),
        metadata,
        geometry,
        num_colour,
        limits,
    )?;
    Ok((assembled, lf_dequant, patches, splines))
}

/// Decodes one LF-group or pass-group modular sub-bitstream and copies the
/// result back into the frame-wide channel list.
#[expect(
    clippy::too_many_arguments,
    reason = "shared by G.2.3 and G.4.2, which differ only in these parameters"
)]
fn decode_group_section(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    single_reader: Option<&mut BitReader<'_>>,
    section: usize,
    partial: &mut crate::modular::PartialModular,
    selected: &[usize],
    rect: Rect,
    global_tree: Option<&GlobalTree>,
    options: &ModularOptions,
    guard: &mut AllocGuard,
) -> Result<()> {
    // H.1: a sub-bitstream with no channels is not read at all.
    if selected.is_empty() {
        return Ok(());
    }

    match single_reader {
        Some(reader) => {
            decode_group_channels(reader, partial, selected, rect, global_tree, options, guard)
        }
        None => {
            let slice = section_slice(codestream, base, toc, section)?;
            if slice.is_empty() {
                return Ok(());
            }
            let mut reader = BitReader::new(slice);
            decode_group_channels(
                &mut reader,
                partial,
                selected,
                rect,
                global_tree,
                options,
                guard,
            )
        }
    }
}

/// One pass group's TOC section, in the order the serial loop visits it.
struct GroupSection {
    rect: Rect,
    section: usize,
    stream_index: u32,
}

/// The G.4.2 pass-group loop of a multi-section modular frame, with the
/// sub-bitstreams decoded on a `std::thread::scope` pool.
///
/// **Same samples and same outcome as the serial loop, by construction.**
/// Each group is its own TOC section with its own reader, its own stream
/// index, read-only access to the global tree, and its own freshly decoded
/// channels: no group reads anything another group writes. The pool decodes
/// a wave of up to one group per worker; the main thread then copies each
/// group's channels into the frame in group order, exactly as the serial
/// loop does. The channel layout a group decodes into depends only on the
/// frame's channel shapes, which group decoding never changes, so it is
/// computed up front.
///
/// The workers are spawned once, outside the wave loop, and stay alive for
/// every wave (the gather/scatter pool in [`scatter_groups`] is per wave and
/// unchanged). Each worker owns one job channel and one result channel, and
/// a wave sends at most one job per worker channel, so a worker can never be
/// awaited for a job it was not given. Jobs carry the group by reference
/// into `sections` (which outlives the scope) and own their spec vector, so
/// nothing borrows a wave-local layout.
///
/// The allocation guard is cumulative, so the workers cannot share it. Each
/// gets a private budget of `remaining / wave` (keeping the wave's combined
/// peak within what the guard has left), and its charge is replayed into the
/// real guard in group order. The decoder never releases a charge, so a
/// group's final charge is its peak, and a group whose charge fits the real
/// guard here would have fitted in the serial decode too. Anything else — a
/// worker error of any kind, including running out of its share, or a charge
/// that does not fit — re-decodes that group serially against the real
/// guard, which reproduces the serial decode's result or error exactly.
#[expect(
    clippy::too_many_arguments,
    reason = "the serial loop's inputs, passed through unchanged"
)]
fn decode_group_sections_threaded(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    sections: &[GroupSection],
    partial: &mut crate::modular::PartialModular,
    selected: &[usize],
    global_tree: Option<&GlobalTree>,
    options: &ModularOptions,
    guard: &mut AllocGuard,
) -> Result<()> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    if sections.is_empty() {
        return Ok(());
    }
    let layouts: Vec<GroupLayout> = sections
        .iter()
        .map(|job| group_channel_layout(partial, selected, job.rect))
        .collect();
    let workers = crate::parallel::worker_count(sections.len(), 1).max(1);
    if workers <= 1 {
        for (job, layout) in sections.iter().zip(&layouts) {
            if let Some(decoded) = decode_group_image(
                codestream,
                base,
                toc,
                job,
                &layout.0,
                global_tree,
                options,
                guard,
            )? {
                scatter_group_channels(partial, selected, &layout.1, decoded);
            }
        }
        return Ok(());
    }

    // Dynamic work-stealing across all groups with a bounded in-flight window
    // (`max_queued = workers * 2`) so no worker sits idle at wave barriers and
    // peak memory stays tightly bounded within `guard.remaining()`.
    let max_queued = workers * 2;
    let max_live = workers.saturating_add(max_queued);
    let share = guard.remaining() / u64::try_from(max_live).unwrap_or(u64::MAX).max(1);
    let next_idx = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let mut next_commit = 0usize;

    std::thread::scope(|scope| {
        let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<GroupOutcome>(max_queued);
        let layouts_ref = &layouts;
        let next_ref = &next_idx;
        let stop_ref = &stop;

        for _ in 0..workers {
            let tx = out_tx.clone();
            scope.spawn(move || {
                while !stop_ref.load(Ordering::Acquire) {
                    let index = next_ref.fetch_add(1, Ordering::Relaxed);
                    let (Some(job), Some(layout)) = (sections.get(index), layouts_ref.get(index))
                    else {
                        break;
                    };
                    let mut budget = AllocGuard::new(&Limits {
                        max_alloc_bytes: share,
                        ..Limits::relaxed()
                    });
                    let decoded = decode_group_image(
                        codestream,
                        base,
                        toc,
                        job,
                        &layout.0,
                        global_tree,
                        options,
                        &mut budget,
                    );
                    if tx.send((index, decoded, budget.charged())).is_err() {
                        break;
                    }
                }
            });
        }
        drop(out_tx);

        let mut pending: Vec<Option<(Result<Option<ModularImage>>, u64)>> =
            (0..sections.len()).map(|_| None).collect();
        while next_commit < sections.len() {
            let Ok((index, decoded, charged)) = out_rx.recv() else {
                break;
            };
            if let Some(slot) = pending.get_mut(index) {
                *slot = Some((decoded, charged));
            }
            while next_commit < sections.len() {
                let Some(slot) = pending.get_mut(next_commit) else {
                    break;
                };
                if slot.is_none() {
                    break;
                }
                match slot.take() {
                    Some((Ok(decoded), charged)) if charged <= guard.remaining() => {
                        if guard.charge(charged).is_err() {
                            stop.store(true, Ordering::Release);
                            break;
                        }
                        if let (Some(img), Some((_, origins))) = (decoded, layouts.get(next_commit))
                        {
                            scatter_group_channels(partial, selected, origins, img);
                        }
                        next_commit += 1;
                    }
                    _ => {
                        stop.store(true, Ordering::Release);
                        break;
                    }
                }
            }
            if stop.load(Ordering::Acquire) {
                break;
            }
        }
        // Drop receiver and uncharged buffered images before the scope joins
        // workers, so serial fallback below sees a clean allocation peak.
        drop(out_rx);
        pending.clear();
    });

    // Any group from `next_commit` onwards (e.g. a worker error or tight-budget
    // overflow) is replayed serially against the real guard for exact error
    // semantics.
    for (job, layout) in sections.iter().zip(&layouts).skip(next_commit) {
        if let Some(decoded) = decode_group_image(
            codestream,
            base,
            toc,
            job,
            &layout.0,
            global_tree,
            options,
            guard,
        )? {
            scatter_group_channels(partial, selected, &layout.1, decoded);
        }
    }
    Ok(())
}

/// The reading half of [`decode_group_section`] for one multi-section group:
/// its decoded channels, or `None` for an empty section (which the serial
/// path skips without reading).
#[expect(
    clippy::too_many_arguments,
    reason = "one group's slice of the serial loop's inputs"
)]
fn decode_group_image(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    job: &GroupSection,
    specs: &[ChannelSpec],
    global_tree: Option<&GlobalTree>,
    options: &ModularOptions,
    guard: &mut AllocGuard,
) -> Result<Option<ModularImage>> {
    let slice = section_slice(codestream, base, toc, job.section)?;
    if slice.is_empty() {
        return Ok(None);
    }
    let mut reader = BitReader::new(slice);
    let options = ModularOptions {
        stream_index: job.stream_index,
        ..*options
    };
    let source = tree_source(global_tree, true);
    Ok(Some(decode_sub_bitstream_with(
        &mut reader,
        specs,
        &options,
        source,
        guard,
    )?))
}

/// One group's channel shapes and their origins in the frame-wide channels.
type GroupLayout = (Vec<ChannelSpec>, Vec<(u32, u32)>);

/// One worker's result: the group index it decoded, the outcome and the charge.
type GroupOutcome = (usize, Result<Option<ModularImage>>, u64);

/// G.2.3 / G.4.2: the shapes one group decodes its selected channels into,
/// and where each lands in the frame-wide channel.
fn group_channel_layout(
    partial: &crate::modular::PartialModular,
    selected: &[usize],
    rect: Rect,
) -> GroupLayout {
    let mut specs = Vec::with_capacity(selected.len());
    let mut origins = Vec::with_capacity(selected.len());
    for &i in selected {
        let Some(c) = partial.channels().get(i) else {
            continue;
        };
        let (hshift, vshift) = (c.hshift().max(0) as u32, c.vshift().max(0) as u32);
        // G.2.3 / G.4.2: "the group dimensions and the x,y offsets are
        // right-shifted by hshift (for x and width) and vshift (for y and
        // height)". Taken as: the origin shifts exactly (group origins are
        // multiples of group_dim, hence of 2^shift), and the extent is the
        // difference of the two shifted edges rounded up, so the group
        // rectangles tile the shifted channel exactly even when the frame's
        // last group is partial. A literal `width >> hshift` would drop the
        // final column of an odd-sized channel.
        let x0 = rect.x0 >> hshift;
        let y0 = rect.y0 >> vshift;
        let x1 = (rect.x0 + rect.width).div_ceil(1u32 << hshift);
        let y1 = (rect.y0 + rect.height).div_ceil(1u32 << vshift);
        specs.push(ChannelSpec::with_shifts(
            x1.saturating_sub(x0).min(c.width().saturating_sub(x0)),
            y1.saturating_sub(y0).min(c.height().saturating_sub(y0)),
            c.hshift(),
            c.vshift(),
        ));
        origins.push((x0, y0));
    }
    (specs, origins)
}

/// "The decoded modular group data is then copied into the partially
/// decoded GlobalModular image in the corresponding positions."
fn scatter_group_channels(
    partial: &mut crate::modular::PartialModular,
    selected: &[usize],
    origins: &[(u32, u32)],
    decoded: ModularImage,
) {
    let channels = decoded.into_channels();
    for ((&target, source_channel), &(x0, y0)) in
        selected.iter().zip(channels.iter()).zip(origins.iter())
    {
        let Some(dest) = partial.channels_mut().get_mut(target) else {
            continue;
        };
        for y in 0..source_channel.height() {
            dest.write_row(x0, y0 + y, source_channel.row(y));
        }
    }
}

/// One LF-group or pass-group modular sub-bitstream, read from `reader` at its
/// current position and copied back into the frame-wide channel list.
///
/// Split from [`decode_group_section`] because a `kVarDCT` frame reaches the
/// same two sub-bitstreams (G.2.3, G.4.2) from the middle of a section it is
/// already reading — `ModularLfGroup` sits between `LfQuant` and `HfMetadata`,
/// and `Modular group data` follows the HF coefficients — so it has a reader
/// but no section index. G.2.3 and G.4.2 are one code path for both encodings;
/// only the channel selection differs, and that is the caller's.
fn decode_group_channels(
    reader: &mut BitReader<'_>,
    partial: &mut crate::modular::PartialModular,
    selected: &[usize],
    rect: Rect,
    global_tree: Option<&GlobalTree>,
    options: &ModularOptions,
    guard: &mut AllocGuard,
) -> Result<()> {
    if selected.is_empty() {
        return Ok(());
    }

    let (specs, origins) = group_channel_layout(partial, selected, rect);
    let source = tree_source(global_tree, true);
    let decoded = decode_sub_bitstream_with(reader, &specs, options, source, guard)?;
    scatter_group_channels(partial, selected, &origins, decoded);
    Ok(())
}

/// G.2.3's channel selection: every not-yet-decoded channel whose `hshift`
/// *and* `vshift` are at least 3.
fn lf_group_selection(
    partial: &crate::modular::PartialModular,
    first_undecoded: usize,
) -> Vec<usize> {
    (first_undecoded..partial.channels().len())
        .filter(|&i| {
            partial
                .channels()
                .get(i)
                .is_some_and(|c| c.hshift() >= 3 && c.vshift() >= 3)
        })
        .collect()
}

/// The per-pass inputs to G.4.2's channel selection.
struct PassSelection {
    /// First channel the `GlobalModular` section left undecoded.
    first_undecoded: usize,
    /// `nb_meta_channels` of the frame-wide channel list.
    nb_meta: usize,
    /// `group_dim` of the frame.
    group_dim: u32,
    /// G.4.2's `minshift` for this pass.
    minshift: i32,
    /// G.4.2's `maxshift` for this pass.
    maxshift: i32,
}

/// G.4.2's channel selection for one pass.
///
/// See [`G42_SIZE_TEST_IS_SHIFTED`] for the one reading in it that the clause
/// leaves open.
fn pass_group_selection(
    partial: &crate::modular::PartialModular,
    sel: &PassSelection,
    decoded_in_pass: &[bool],
) -> Vec<usize> {
    (sel.first_undecoded..partial.channels().len())
        .filter(|&i| {
            if i < sel.nb_meta || decoded_in_pass.get(i).copied().unwrap_or(true) {
                return false;
            }
            let Some(c) = partial.channels().get(i) else {
                return false;
            };
            if !G42_SIZE_TEST_IS_SHIFTED
                && c.width() <= sel.group_dim
                && c.height() <= sel.group_dim
            {
                return false;
            }
            if G42_SIZE_TEST_IS_SHIFTED
                && c.width() <= (sel.group_dim >> c.hshift().clamp(0, 31))
                && c.height() <= (sel.group_dim >> c.vshift().clamp(0, 31))
            {
                return false;
            }
            if c.hshift() >= 3 && c.vshift() >= 3 {
                return false;
            }
            let m = c.hshift().min(c.vshift());
            sel.minshift <= m && m < sel.maxshift
        })
        .collect()
}

/// Picks the tree source for a sub-bitstream (H.2).
const fn tree_source(global: Option<&GlobalTree>, restart: bool) -> TreeSource<'_> {
    match global {
        Some(global) => TreeSource::Global { global, restart },
        None => TreeSource::Local,
    }
}

/// Turns the final channel list into output planes (G.4.2, last paragraph).
fn assemble(
    channels: Vec<Channel>,
    metadata: &ImageMetadata,
    geometry: &FrameGeometry,
    num_colour: usize,
    limits: &Limits,
) -> Result<DecodedImage> {
    let expected = num_colour + metadata.num_extra();
    if channels.len() != expected {
        return Err(DecodeError::out_of_range(
            "decoded channel count",
            "G.1.3",
            channels.len() as u64,
        ));
    }
    let _ = limits;

    let mut planes = Vec::with_capacity(channels.len());
    for (index, channel) in channels.into_iter().enumerate() {
        let bits = if index < num_colour {
            metadata.bit_depth.bits_per_sample()
        } else {
            metadata
                .ec_info
                .get(index - num_colour)
                .map_or(8, |info| info.bit_depth.bits_per_sample())
        };
        let (width, height) = (channel.width(), channel.height());
        // Move the samples out of the channel instead of copying them: the
        // channel is dead after this loop. The exact-length check keeps the
        // old copying behaviour for any channel that is not exactly
        // `width * height` samples.
        let samples = if channel.samples().len() as u64 == u64::from(width) * u64::from(height) {
            channel.into_samples()
        } else {
            channel.samples().to_vec()
        };
        planes.push(Plane {
            width,
            height,
            bits_per_sample: bits,
            samples,
        });
    }

    Ok(DecodedImage {
        width: geometry.width(),
        height: geometry.height(),
        planes,
        num_colour_channels: num_colour,
        // Filled in by `decode`: the profile belongs to the codestream, not to
        // any one frame (Table A.1).
        icc_profile: None,
        float_planes: None,
        colour_encoding: metadata.colour_encoding,
        tone_mapping: metadata.tone_mapping,
    })
}

// ---------------------------------------------------------------------------
// The kVarDCT frame (Annexes G and I, Annex J, L.2)
// ---------------------------------------------------------------------------

/// One LF group's decoded state, held until the pass groups that reference it
/// have been decoded.
struct LfGroupState {
    /// G.2.2's quantized LF planes. Kept alongside the dequantized ones
    /// because I.4's block context reads the *quantized* `qdc` while I.8
    /// reads the dequantized samples — two different numbers at the same
    /// coordinate, and conflating them is exactly the kind of mistake the
    /// typed split exists to prevent.
    ///
    /// `None` under `kUseLfFrame`, where G.2.2 is skipped outright: the clause
    /// then declares every `LfQuant` sample to be `-inf`, so `lf_idx` is
    /// always zero and `qdc` has no other reader.
    quant: Option<crate::vardct::lf::LfQuantPlanes>,
    /// I.5.2's output: dequantized, CfL-corrected, smoothed LF planes.
    lf: crate::vardct::lf::DequantizedLf,
    /// G.2.4's `Sharpness` plane, one sample per 8x8 block.
    sharpness: Channel,
    /// I.6's HF chroma-from-luma factors, one per 64x64 tile.
    cfl: crate::vardct::cfl::CflFactors,
    /// G.2.4's greedy varblock placement, LF-group-relative.
    placements: Vec<crate::vardct::hf_meta::VarblockPlacement>,
}

/// One pass group's decoded HF coefficients, held until every pass is in.
/// One pass group's decoded HF read: the section reader positioned after
/// the coefficients, and the bytes the group charged.
type HfOutcome<'a> = (Result<BitReader<'a>>, u64);

/// One pass group's HF section, prepared serially for the worker pool.
struct HfGroupJob {
    rect: Rect,
    section: usize,
    params: crate::vardct::hf_coeff::HfGroupParams,
    ec_options: ModularOptions,
}

/// I.4 for every group of one pass of a multi-section frame, on a
/// `std::thread::scope` pool. Returns, per group in group order, the
/// section reader positioned after the HF coefficients (where G.4.2's
/// modular group data starts) and the bytes the group charged.
///
/// **Same coefficients as the serial loop, by construction.** Each group
/// has its own TOC section and reader and its own `GroupState`, and its
/// coefficients depend only on those, the pass's read-only orders and
/// block-context model, and the pass's histograms *as `restart` leaves
/// them*. `restart` re-initializes the only state a read mutates — the ANS
/// state and the LZ77 window — so each worker's clone of the histograms,
/// restarted at every group, decodes exactly what the shared decoder does.
///
/// Each worker meters its groups against a copy of the guard as the pass
/// found it, which has at least the headroom the serial decode would have
/// had at each of those groups; the caller replays every group's charge into
/// the real guard in group order, before that group's modular data, and
/// returns the first error in group order — so a decode that succeeds
/// serially succeeds here with the same charges, and one that fails, fails
/// at the same group. The workers' transient overshoot is bounded by one
/// non-zeros grid per worker.
#[expect(
    clippy::too_many_arguments,
    reason = "the serial loop's per-pass inputs, passed through unchanged"
)]
fn decode_hf_groups_threaded<'a>(
    codestream: &'a [u8],
    base: usize,
    toc: &Toc,
    jobs: &[HfGroupJob],
    groups: &mut [GroupState],
    hshift: [u32; 3],
    vshift: [u32; 3],
    orders: &crate::vardct::order::OrderLookup<'_>,
    histograms: &jpxl_entropy::SymbolDecoder,
    model: &crate::vardct::block_ctx::HfBlockContext,
    guard: &AllocGuard,
) -> Vec<HfOutcome<'a>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let states: Vec<Mutex<&mut GroupState>> = groups.iter_mut().map(Mutex::new).collect();
    let slots: Vec<Mutex<Option<HfOutcome<'a>>>> = jobs.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let workers = crate::parallel::worker_count(jobs.len(), 1);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut decoder = histograms.clone();
                let mut hf_scratch = crate::vardct::hf_coeff::HfDecodeScratch::default();
                let mut budget = *guard;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let (Some(job), Some(state), Some(slot)) =
                        (jobs.get(i), states.get(i), slots.get(i))
                    else {
                        break;
                    };
                    let before = budget.charged();
                    let decoded = (|| -> Result<BitReader<'a>> {
                        let mut state = state
                            .lock()
                            .map_err(|_| unsupported("a poisoned group state", "18181-1 G.4"))?;
                        let state = &mut **state;
                        let mut reader =
                            BitReader::new(section_slice(codestream, base, toc, job.section)?);
                        crate::vardct::hf_coeff::decode_hf_group_subsampled_with_scratch(
                            &mut reader,
                            &job.params,
                            hshift,
                            vshift,
                            &state.varblocks,
                            orders,
                            &mut decoder,
                            model,
                            &mut state.coefficients,
                            &mut hf_scratch,
                            &mut budget,
                        )?;
                        Ok(reader)
                    })();
                    let charged = budget.charged().saturating_sub(before);
                    if let Ok(mut slot) = slot.lock() {
                        *slot = Some((decoded, charged));
                    }
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner().ok().flatten().unwrap_or_else(|| {
                (
                    Err(unsupported("a pass group no worker decoded", "18181-1 G.4")),
                    0,
                )
            })
        })
        .collect()
}

struct GroupState {
    /// Index into `geometry.group_rect`.
    group: u64,
    /// The LF group this group sits in.
    lf_index: u64,
    /// The group's varblocks, group-relative, in raster order.
    varblocks: Vec<crate::vardct::hf_coeff::HfVarblock>,
    /// Quantized coefficients, accumulated over every pass.
    coefficients: crate::vardct::hf_coeff::HfCoefficients,
}

/// Buckets every LF group's varblock placements into child groups in one O(V)
/// pass, preserving raster order within each group.
fn bucket_varblocks_by_group(
    geometry: &FrameGeometry,
    lf_groups: &[LfGroupState],
    hshift: [u32; 3],
    vshift: [u32; 3],
) -> Result<Vec<Vec<crate::vardct::hf_coeff::HfVarblock>>> {
    use crate::vardct::hf_coeff::HfVarblock;

    let num_groups = usize::try_from(geometry.num_groups())
        .map_err(|_| unsupported("an oversized group grid", "18181-1 G.4"))?;
    let group_dim = geometry.group_dim();
    let groups_x = geometry.width().div_ceil(group_dim);
    let mut buckets: Vec<Vec<HfVarblock>> = vec![Vec::new(); num_groups];

    for (lf_index, state) in lf_groups.iter().enumerate() {
        let lf_rect = geometry
            .lf_group_rect(lf_index as u64)
            .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
        for p in &state.placements {
            let (x, y) = (p.position.bx(), p.position.by());
            let gx = (lf_rect.x0 + x * 8) / group_dim;
            let gy = (lf_rect.y0 + y * 8) / group_dim;
            let group_idx = usize::try_from(u64::from(gy) * u64::from(groups_x) + u64::from(gx))
                .unwrap_or(usize::MAX);
            let origin_bx = (gx * group_dim - lf_rect.x0) / 8;
            let origin_by = (gy * group_dim - lf_rect.y0) / 8;
            if let Some(bucket) = buckets.get_mut(group_idx) {
                bucket.push(HfVarblock {
                    bx: x - origin_bx,
                    by: y - origin_by,
                    transform: p.transform,
                    hf_mul: p.hf_mul,
                    // I.4's qdc is LfQuant at the varblock's top-left block, in
                    // the clause's [X, Y, B] channel order. Under kUseLfFrame
                    // there is no LfQuant and G.2.2 pins lf_idx to zero.
                    qdc: state.quant.as_ref().map_or([0; 3], |q| {
                        [
                            q.x.get(x >> hshift[0], y >> vshift[0]),
                            q.y.get(x >> hshift[1], y >> vshift[1]),
                            q.b.get(x >> hshift[2], y >> vshift[2]),
                        ]
                    }),
                });
            }
        }
    }

    Ok(buckets)
}

/// One rendered channel block span inside [`GroupScatterBuf::samples`].
#[derive(Debug, Clone, Copy)]
struct RenderedSpan {
    channel: usize,
    ox: u32,
    oy: u32,
    rows: u32,
    cols: u32,
    offset: usize,
}

/// Flat reusable per-worker staging buffer for one rendered group, eliminating
/// per-varblock heap allocations (`SampleBlock` and `sigma_cells` `Vec`s).
#[derive(Default)]
struct GroupScatterBuf {
    samples: Vec<f32>,
    spans: Vec<RenderedSpan>,
    sigma_cells: Vec<(usize, usize, f32, f32)>,
}

/// Destination frame buffers guarded by a short-held mutex during scatter.
///
/// Because `place_varblocks` proves varblocks strictly partition every LF group
/// without overlap, every frame pixel and 8x8 sigma cell is written exactly
/// once — so scatter order cannot change a single bit of the output.
struct ScatterTarget<'a> {
    planes: &'a mut crate::vardct::render::ColourPlanes,
    sub_planes: &'a mut Option<[Vec<f32>; 3]>,
    ch_dims: [(u32, u32); 3],
    sigma: &'a mut crate::vardct::render::SigmaPlanes,
}

/// Renders every varblock of one group (I.5.3, I.6, I.8, I.9) into `buf`,
/// reusing `scratch` and `buf` with zero per-varblock heap allocations.
#[expect(
    clippy::too_many_arguments,
    reason = "group render inputs plus reusable per-worker scratch and staging buffer"
)]
fn render_group_into_buf(
    group: u64,
    lf_index: u64,
    varblocks: &[crate::vardct::hf_coeff::HfVarblock],
    coefficients: &crate::vardct::hf_coeff::HfCoefficients,
    geometry: &FrameGeometry,
    lf_groups: &[LfGroupState],
    dequant: &crate::vardct::render::HfDequantParams<'_>,
    filter: &crate::frame::restoration::RestorationFilter,
    hshift: [u32; 3],
    vshift: [u32; 3],
    scratch: &mut crate::vardct::render::VarblockRenderScratch,
    buf: &mut GroupScatterBuf,
) -> Result<()> {
    use crate::vardct::render;

    let rect = geometry
        .group_rect(group)
        .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
    let lf_rect = geometry
        .lf_group_rect(lf_index)
        .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
    let lf_state = lf_groups
        .get(usize::try_from(lf_index).unwrap_or(usize::MAX))
        .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
    let origin_bx = (rect.x0 - lf_rect.x0) / 8;
    let origin_by = (rect.y0 - lf_rect.y0) / 8;
    let subsampled = hshift != [0; 3] || vshift != [0; 3];

    buf.samples.clear();
    buf.spans.clear();
    buf.sigma_cells.clear();

    for (index, vb) in varblocks.iter().enumerate() {
        let (bx, by) = (vb.bx + origin_bx, vb.by + origin_by);
        if !subsampled {
            render::render_varblock_into(
                vb.transform,
                [
                    coefficients.block(index, 0)?,
                    coefficients.block(index, 1)?,
                    coefficients.block(index, 2)?,
                ],
                vb.hf_mul,
                dequant,
                lf_state.cfl.at_pixel(bx * 8, by * 8),
                [&lf_state.lf.x, &lf_state.lf.y, &lf_state.lf.b],
                bx,
                by,
                scratch,
            )?;
            let x0 = lf_rect.x0 + bx * 8;
            let y0 = lf_rect.y0 + by * 8;
            for (c, block) in scratch.samples().iter().enumerate() {
                let offset = buf.samples.len();
                buf.samples.extend_from_slice(block.as_slice());
                buf.spans.push(RenderedSpan {
                    channel: c,
                    ox: x0,
                    oy: y0,
                    rows: small(block.rows()),
                    cols: small(block.cols()),
                    offset,
                });
            }
        } else {
            let lf_planes = [&lf_state.lf.x, &lf_state.lf.y, &lf_state.lf.b];
            for (c, ((&hs, &vs), lf_plane)) in
                hshift.iter().zip(&vshift).zip(&lf_planes).enumerate()
            {
                if (vb.bx & ((1u32 << hs) - 1)) != 0 || (vb.by & ((1u32 << vs) - 1)) != 0 {
                    continue;
                }
                let lf_bx = bx >> hs;
                let lf_by = by >> vs;
                let ox = (lf_rect.x0 >> hs) + lf_bx * 8;
                let oy = (lf_rect.y0 >> vs) + lf_by * 8;
                render::render_varblock_channel_into(
                    vb.transform,
                    c,
                    coefficients.block(index, c)?,
                    vb.hf_mul,
                    dequant,
                    lf_plane,
                    lf_bx,
                    lf_by,
                    scratch,
                )?;
                if let Some(block) = scratch.sample(c) {
                    let offset = buf.samples.len();
                    buf.samples.extend_from_slice(block.as_slice());
                    buf.spans.push(RenderedSpan {
                        channel: c,
                        ox,
                        oy,
                        rows: small(block.rows()),
                        cols: small(block.cols()),
                        offset,
                    });
                }
            }
        }

        // J.4.3's sigma field, over the frame's 8x8-block grid.
        let (rows, cols) = vb.transform.block_dims();
        let (block_rows, block_cols) = (small(rows), small(cols));
        let vb_sigma = render::varblock_epf_sigma(
            dequant,
            vb.hf_mul,
            sharpness_at(&lf_state.sharpness, bx, by),
            filter,
        )?;
        for dy in 0..block_rows {
            for dx in 0..block_cols {
                let s = render::varblock_epf_sigma(
                    dequant,
                    vb.hf_mul,
                    sharpness_at(&lf_state.sharpness, bx + dx, by + dy),
                    filter,
                )?;
                buf.sigma_cells.push((
                    wide((lf_rect.x0 / 8) + bx + dx),
                    wide((lf_rect.y0 / 8) + by + dy),
                    s,
                    vb_sigma,
                ));
            }
        }
    }
    Ok(())
}

/// Copies a rendered group's spans and sigma cells into `target` using fast
/// row-slice `copy_from_slice`.
fn scatter_buf_into_target(buf: &GroupScatterBuf, target: &mut ScatterTarget<'_>) {
    if let Some(sub) = target.sub_planes.as_mut() {
        for span in &buf.spans {
            let Some(&(cw, ch)) = target.ch_dims.get(span.channel) else {
                continue;
            };
            let Some(dst_plane) = sub.get_mut(span.channel) else {
                continue;
            };
            let copy_rows =
                (span.rows as usize).min((ch as usize).saturating_sub(span.oy as usize));
            let copy_cols =
                (span.cols as usize).min((cw as usize).saturating_sub(span.ox as usize));
            let stride = span.cols as usize;
            let dst_w = cw as usize;
            for r in 0..copy_rows {
                let src_start = span.offset + r * stride;
                let dst_start = (span.oy as usize + r) * dst_w + span.ox as usize;
                if let (Some(src), Some(dst)) = (
                    buf.samples.get(src_start..src_start + copy_cols),
                    dst_plane.get_mut(dst_start..dst_start + copy_cols),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    } else {
        let dst_w = target.planes.width as usize;
        let dst_h = target.planes.height as usize;
        for span in &buf.spans {
            let Some(dst_plane) = target.planes.planes.get_mut(span.channel) else {
                continue;
            };
            let copy_rows = (span.rows as usize).min(dst_h.saturating_sub(span.oy as usize));
            let copy_cols = (span.cols as usize).min(dst_w.saturating_sub(span.ox as usize));
            let stride = span.cols as usize;
            for r in 0..copy_rows {
                let src_start = span.offset + r * stride;
                let dst_start = (span.oy as usize + r) * dst_w + span.ox as usize;
                if let (Some(src), Some(dst)) = (
                    buf.samples.get(src_start..src_start + copy_cols),
                    dst_plane.get_mut(dst_start..dst_start + copy_cols),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    for &(bx, by, s, vb_sigma) in &buf.sigma_cells {
        target.sigma.set(bx, by, s, vb_sigma);
    }
}

/// Output of the LF stage of a kVarDCT frame: the smoothed LF groups plus
/// everything the HF passes still need. [`decode_vardct_frame`] continues
/// with HfGlobal; an LF-only decode finishes the smoothed groups directly
/// at 1/8 resolution instead.
struct LfStageOutput {
    lf_groups: Vec<LfGroupState>,
    patches: crate::frame::patches::PatchDictionary,
    splines: jpxl_core::splines::SplinesBundle,
    noise_params: Option<crate::frame::noise::NoiseParams>,
    lf_dequant: crate::vardct::quantizer::LfChannelDequantization,
    vardct: crate::vardct::quantizer::LfGlobalVarDct,
    global_tree: Option<crate::modular::GlobalTree>,
    ec_partial: crate::modular::PartialModular,
    use_lf_frame: bool,
}

/// LfGlobal (G.1), the LfGroup sections (G.2) and I.5.2's frame-wide LF
/// smoothing: the shared prefix of a full VarDCT decode and an LF-only one.
///
/// For single-section frames `single_reader` is advanced through the LF
/// structures in place; the caller continues it into HfGlobal.
#[allow(clippy::too_many_arguments)]
fn decode_lf_stage<'a>(
    codestream: &'a [u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    lf_frames: &LfFrameSlots,
    single: bool,
    single_reader: &mut BitReader<'a>,
    modular_options: ModularOptions,
    guard: &mut AllocGuard,
) -> Result<LfStageOutput> {
    use crate::vardct::cfl::CflFactors;
    use crate::vardct::hf_meta::{place_varblocks, read_hf_metadata};
    use crate::vardct::lf::{dequantize_lf, read_lf_quant};
    use crate::vardct::quantizer::{read_lf_channel_dequantization, read_lf_global_vardct};

    let metadata = &headers.metadata;

    let (ec_specs, _) = initial_channels(header, metadata, geometry)?;
    let group_dim = geometry.group_dim();

    // ---- LfGlobal (G.1) --------------------------------------------------
    let (patches, splines, noise_params, lf_dequant, vardct, global_tree, mut ec_partial) = {
        let mut owned;
        let reader: &mut BitReader<'_> = if single {
            &mut *single_reader
        } else {
            owned = BitReader::new(section_slice(codestream, base, toc, 0)?);
            &mut owned
        };
        // K.3.1 is the FIRST row of Table G.1, ahead of everything else in
        // LfGlobal. Reading it late shifts every subsequent field.
        let patches = if header.flags.patches() {
            crate::frame::patches::read_patches(
                reader,
                metadata.num_extra(),
                // K.3.1's containment check ("the width x height rectangle
                // ... is fully contained within the frame") is against the
                // frame K.3.2 draws on, which K.1 has already upsampled.
                geometry.upsampled_width(),
                geometry.upsampled_height(),
                crate::frame::patches::max_num_patches(
                    geometry.upsampled_width(),
                    geometry.upsampled_height(),
                ),
                guard,
            )?
        } else {
            crate::frame::patches::PatchDictionary::default()
        };
        // K.4.1 is the second row of Table G.1, between patches and noise.
        let splines = if header.flags.splines() {
            crate::frame::splines::read_splines(
                reader,
                geometry.upsampled_width(),
                geometry.upsampled_height(),
                guard,
            )?
        } else {
            jpxl_core::splines::SplinesBundle::default()
        };
        // K.5.1 is the third row of Table G.1, after patches and splines.
        let noise_params = if header.flags.noise() {
            Some(crate::frame::noise::read_noise_params(reader)?)
        } else {
            None
        };
        let lf_dequant = read_lf_channel_dequantization(reader)?;
        let vardct = read_lf_global_vardct(reader, guard)?;
        // G.1.3 GlobalModular: the leading Bool() is read whatever the channel
        // count. With no extra channels the channel list is empty and H.1 says
        // such a sub-bitstream is not read at all — so the `Bool()` is the
        // only thing this row contributes for a plain colour-only frame.
        let have_global_tree = reader.read_bool()?;
        let global_tree = if have_global_tree {
            Some(read_global_tree(reader, &modular_options, guard)?)
        } else {
            None
        };
        let ec_partial = decode_sub_bitstream_partial(
            reader,
            &ec_specs,
            &modular_options,
            tree_source(global_tree.as_ref(), true),
            ChannelStop::GlobalModular { group_dim },
            guard,
        )?;
        (
            patches,
            splines,
            noise_params,
            lf_dequant,
            vardct,
            global_tree,
            ec_partial,
        )
    };

    let ec_first_undecoded = ec_partial.first_undecoded();

    let multipliers = vardct.quantizer.lf_multipliers(&lf_dequant);
    let smoothing = header.flags.adaptive_lf_smoothing();

    // G.2.2: with kUseLfFrame the whole `LF coefficients` row is skipped —
    // no `extra_precision`, no `LfQuant` sub-bitstream — and so is I.5.2,
    // which carries chroma-from-luma for LF (I.6 says so in its own words) and
    // the adaptive smoothing pass with it. The samples come from
    // `LFFrame[frame_header.lf_level]` instead.
    let use_lf_frame = header.flags.use_lf_frame();
    let lf_frame = if use_lf_frame {
        Some(lf_frame_slot(lf_frames, header.lf_level, geometry)?)
    } else {
        None
    };

    // ---- LfGroup sections (G.2) -----------------------------------------
    let num_lf_groups = geometry.num_lf_groups();
    let num_lf_usize = usize::try_from(num_lf_groups)
        .map_err(|_| unsupported("an oversized LF group grid", "18181-1 G.2"))?;
    let (hshift, vshift) = crate::vardct::lf::jpeg_upsampling_shifts(header.jpeg_upsampling);
    let (max_h, max_v) = crate::vardct::lf::jpeg_upsampling_max_shifts(header.jpeg_upsampling);
    let subsampled = hshift != [0; 3] || vshift != [0; 3];
    let ec_lf_selected = lf_group_selection(&ec_partial, ec_first_undecoded);

    let decode_one_lf_group = |lf_index: u64,
                               reader: &mut BitReader<'_>,
                               ec_partial_opt: Option<&mut crate::modular::PartialModular>,
                               budget: &mut AllocGuard|
     -> Result<LfGroupState> {
        let rect = geometry
            .lf_group_rect(lf_index)
            .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
        let mut options = ModularOptions {
            stream_index: stream_index_of::lf_coefficients(geometry, lf_index)?,
            ..modular_options
        };
        let quant = if use_lf_frame {
            None
        } else {
            Some(read_lf_quant(
                reader,
                rect.width,
                rect.height,
                header.jpeg_upsampling,
                &options,
                tree_source(global_tree.as_ref(), true),
                budget,
            )?)
        };

        if let Some(ec_partial_mut) = ec_partial_opt {
            options.stream_index = stream_index_of::modular_lf_group(geometry, lf_index)?;
            decode_group_channels(
                reader,
                ec_partial_mut,
                &ec_lf_selected,
                rect,
                global_tree.as_ref(),
                &options,
                budget,
            )?;
        }

        let padded_w = if max_h > 0 {
            rect.width.div_ceil(8 << max_h) * (8 << max_h)
        } else {
            rect.width
        };
        let padded_h = if max_v > 0 {
            rect.height.div_ceil(8 << max_v) * (8 << max_v)
        } else {
            rect.height
        };
        options.stream_index = stream_index_of::hf_metadata(geometry, lf_index)?;
        let meta = read_hf_metadata(
            reader,
            padded_w,
            padded_h,
            &options,
            tree_source(global_tree.as_ref(), true),
            budget,
        )?;
        let placements =
            place_varblocks(&meta.block_info, padded_w.div_ceil(8), padded_h.div_ceil(8))?;

        let lf = match (&quant, lf_frame) {
            (Some(quant), _) => {
                dequantize_lf(quant, &multipliers, &vardct.lf_chan_corr, subsampled, false)?
            }
            (None, Some(frame)) => lf_from_frame(frame, rect),
            (None, None) => {
                return Err(unsupported(
                    "an LF group with no LF source",
                    "18181-1 G.2.2",
                ));
            }
        };

        Ok(LfGroupState {
            quant,
            lf,
            sharpness: meta.sharpness,
            cfl: CflFactors::for_hf(&vardct.lf_chan_corr, meta.x_from_y, meta.b_from_y),
            placements,
        })
    };

    let mut lf_groups: Vec<LfGroupState> = Vec::with_capacity(num_lf_usize);
    if !single && num_lf_usize > 1 && ec_lf_selected.is_empty() {
        // Independent LfGroup sections: decode in parallel via
        // `std::thread::scope` and replay charges/results in LF-group order.
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        type LfGroupOutcome = (Result<LfGroupState>, u64);
        let slots: Vec<Mutex<Option<LfGroupOutcome>>> =
            (0..num_lf_usize).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let workers = crate::parallel::worker_count(num_lf_usize, 1);
        let decode_fn = &decode_one_lf_group;
        let guard_snapshot = *guard;
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let mut budget = guard_snapshot;
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(slot) = slots.get(i) else {
                            break;
                        };
                        let before = budget.charged();
                        let res = (|| -> Result<LfGroupState> {
                            let mut reader =
                                BitReader::new(section_slice(codestream, base, toc, 1 + i)?);
                            decode_fn(i as u64, &mut reader, None, &mut budget)
                        })();
                        let charged = budget.charged().saturating_sub(before);
                        if let Ok(mut s) = slot.lock() {
                            *s = Some((res, charged));
                        }
                    }
                });
            }
        });
        for slot in slots {
            let (res, charged) = slot.into_inner().ok().flatten().unwrap_or_else(|| {
                (
                    Err(unsupported("an LF group no worker decoded", "18181-1 G.2")),
                    0,
                )
            });
            guard.charge(charged)?;
            lf_groups.push(res?);
        }
    } else {
        for lf_index in 0..num_lf_groups {
            let mut owned;
            let reader: &mut BitReader<'_> = if single {
                &mut *single_reader
            } else {
                owned = BitReader::new(section_slice(
                    codestream,
                    base,
                    toc,
                    usize::try_from(1 + lf_index).unwrap_or(0),
                )?);
                &mut owned
            };
            let state = decode_one_lf_group(lf_index, reader, Some(&mut ec_partial), guard)?;
            lf_groups.push(state);
        }
    }

    // ---- I.5.2's adaptive smoothing, over the frame-wide LF image --------
    //
    // Skipped under kUseLfFrame (I.5.2 is skipped in its entirety for such a
    // frame, and the smoothing paragraph is inside it), under
    // kSkipAdaptiveLFSmoothing, and whenever any channel is subsampled.
    if smoothing && !use_lf_frame && !subsampled {
        smooth_lf_image(&mut lf_groups, geometry, &multipliers, guard)?;
    }

    Ok(LfStageOutput {
        lf_groups,
        patches,
        splines,
        noise_params,
        lf_dequant,
        vardct,
        global_tree,
        ec_partial,
        use_lf_frame,
    })
}

/// Decodes one `kVarDCT` frame (Table F.1's four section kinds) into planes.
///
/// The section walk mirrors [`decode_modular_frame`]'s, with the two
/// differences that make VarDCT a different pipeline rather than a variant:
/// `LfGlobal` carries three extra bundles (I.2.1–I.2.3), and the `HfGlobal`
/// section — which a modular frame leaves empty — carries the dequantization
/// matrices and the per-pass coefficient orders and histograms.
///
/// The LF prefix lives in [`decode_lf_stage`], shared with LF-only decoding;
/// what remains here is HfGlobal, the pass groups, and the render tail.
#[expect(
    clippy::too_many_lines,
    reason = "this is Table F.1 read top to bottom; splitting it would hide \
              the one thing a reader needs to see, which is the order the \
              sections are consumed in"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the frame layer needs all of this; a bundle struct would only \
              move the argument list somewhere less visible"
)]
fn decode_vardct_frame(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    references: &ReferenceSlots,
    lf_frames: &LfFrameSlots,
    frame_seed: NoiseFrameSeed,
    capture_pre_ct: bool,
    guard: &mut AllocGuard,
) -> Result<(DecodedImage, Option<ReferenceFrame>)> {
    use crate::vardct::dequant_matrix::{RawMatrixContext, read_hf_global_params_with};
    use crate::vardct::hf_coeff::{HfCoefficients, HfGroupParams, HfVarblock, read_hf_passes};
    use crate::vardct::render;

    let metadata = &headers.metadata;
    check_supported_vardct(header, metadata)?;
    let (hshift, vshift) = crate::vardct::lf::jpeg_upsampling_shifts(header.jpeg_upsampling);
    let subsampled = hshift != [0; 3] || vshift != [0; 3];

    let modular_options = ModularOptions {
        stream_index: 0,
        bits_per_sample: metadata.bit_depth.bits_per_sample(),
        ..ModularOptions::level10()
    };

    let single = geometry.is_single_section();
    let whole = section_slice(codestream, base, toc, 0)?;
    let mut single_reader = BitReader::new(whole);

    // G.1.3's channel list for a kVarDCT frame is the extra channels alone:
    // `num_channels = num_extra`, with the `+ 1` or `+ 3` colour channels only
    // for kModular. They ride the same three sub-bitstreams a modular frame's
    // channels do (G.1.3, G.2.3, G.4.2), interleaved into the sections the
    // VarDCT structures already occupy.
    let group_dim = geometry.group_dim();

    // LfGlobal, the LfGroup sections and I.5.2's smoothing: the shared
    // prefix of a full decode and an LF-only one.
    let LfStageOutput {
        lf_groups,
        patches,
        splines,
        noise_params,
        lf_dequant: _,
        vardct,
        global_tree,
        mut ec_partial,
        use_lf_frame,
    } = decode_lf_stage(
        codestream,
        base,
        toc,
        geometry,
        header,
        headers,
        lf_frames,
        single,
        &mut single_reader,
        modular_options,
        guard,
    )?;

    let ec_first_undecoded = ec_partial.first_undecoded();
    let ec_nb_meta = ec_partial.header().layout().nb_meta_channels;
    let num_lf_groups = geometry.num_lf_groups();

    // ---- HfGlobal (G.3) --------------------------------------------------
    //
    // This section used to be skipped outright, which is why nothing before
    // slice 8 could decode a lossy frame: every dequantization matrix and
    // every coefficient histogram lives here.
    let num_groups = geometry.num_groups();
    let (hf_params, mut passes) = {
        let mut owned;
        let reader: &mut BitReader<'_> = if single {
            &mut single_reader
        } else {
            owned = BitReader::new(section_slice(
                codestream,
                base,
                toc,
                usize::try_from(1 + num_lf_groups).unwrap_or(0),
            )?);
            &mut owned
        };
        // I.2.4 RAW mode reads its 3-channel matrix from a modular
        // sub-bitstream *inline*, at this bit position — not a separate
        // section, so it has to be threaded into the parameter read itself
        // (`RawMatrixContext`) rather than resolved afterwards.
        let raw_ctx = RawMatrixContext {
            options: modular_options,
            tree_source: tree_source(global_tree.as_ref(), true),
            geometry,
        };
        let params = read_hf_global_params_with(reader, num_groups, Some(&raw_ctx), guard)?;
        let passes = read_hf_passes(
            reader,
            header.passes.num_passes,
            vardct.hf_block_ctx.nb_block_ctx(),
            params.num_hf_presets,
            guard,
        )?;
        (params, passes)
    };

    // ---- PassGroup sections (G.4) & I.5.3/I.6/I.8/I.9 render ------------
    let lf_dim = geometry.group_dim() * 8;
    let lf_groups_x = geometry.width().div_ceil(lf_dim);
    let (max_h, max_v) = crate::vardct::lf::jpeg_upsampling_max_shifts(header.jpeg_upsampling);
    let num_groups_usize = usize::try_from(num_groups)
        .map_err(|_| unsupported("an oversized group grid", "18181-1 G.4"))?;

    // O(V) bucketing of every LF group's placements into child groups once.
    let mut group_varblocks = bucket_varblocks_by_group(geometry, &lf_groups, hshift, vshift)?;
    let lf_chan_corr = vardct.lf_chan_corr;

    let ec_pairs = header.passes.pairs_with_implicit_final();
    let mut ec_maxshift = 3i32;
    let mut ec_decoded_in_pass = vec![false; ec_partial.channels().len()];

    let (width, height) = (geometry.width(), geometry.height());
    let [hs0, hs1, hs2] = hshift;
    let [vs0, vs1, vs2] = vshift;
    let ch_dims: [(u32, u32); 3] = [
        (shifted_ceil(width, hs0), shifted_ceil(height, vs0)),
        (shifted_ceil(width, hs1), shifted_ceil(height, vs1)),
        (shifted_ceil(width, hs2), shifted_ceil(height, vs2)),
    ];
    let filter = &header.restoration_filter;
    let weights = upsampling_weights(metadata);

    let (mut planes, sub_planes, sigma, extra) = if header.passes.num_passes == 1 && !single {
        // Single-pass VarDCT fast path: fuse HF entropy decode + zero-alloc
        // varblock render + atomic work-stealing scatter per group inside each
        // worker, reusing one flat `HfCoefficients` arena per worker so all
        // groups' quantized coefficients are never materialized simultaneously.
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let ec_minshift = ec_pairs
            .iter()
            .find(|&&(_, last_pass)| last_pass == 0)
            .map_or(ec_maxshift, |&(downsample, _)| {
                downsample.trailing_zeros() as i32
            });
        let ec_selected = pass_group_selection(
            &ec_partial,
            &PassSelection {
                first_undecoded: ec_first_undecoded,
                nb_meta: ec_nb_meta,
                group_dim,
                minshift: ec_minshift,
                maxshift: ec_maxshift,
            },
            &ec_decoded_in_pass,
        );

        let mut hf_jobs: Vec<(u64, HfGroupJob)> = Vec::with_capacity(num_groups_usize);
        for group in 0..num_groups {
            let rect = geometry
                .group_rect(group)
                .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
            let lf_index =
                u64::from(rect.y0 / lf_dim) * u64::from(lf_groups_x) + u64::from(rect.x0 / lf_dim);
            let blocks_w = rect.width.div_ceil(8 << max_h) << max_h;
            let blocks_h = rect.height.div_ceil(8 << max_v) << max_v;
            let section = 2 + num_lf_groups + group;
            let group_params = HfGroupParams {
                shift: header.passes.shift_for(0),
                blocks_w,
                blocks_h,
                num_hf_presets: hf_params.num_hf_presets,
                lf_idx_is_zero: use_lf_frame,
            };
            let ec_options = ModularOptions {
                stream_index: stream_index_of::modular_group(geometry, 0, group)?,
                ..modular_options
            };
            hf_jobs.push((
                lf_index,
                HfGroupJob {
                    rect,
                    section: usize::try_from(section).unwrap_or(0),
                    params: group_params,
                    ec_options,
                },
            ));
        }

        let mut sub_planes: Option<[Vec<f32>; 3]> = if subsampled {
            let mut p: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (dst, &(cw, ch)) in p.iter_mut().zip(&ch_dims) {
                let cells = u64::from(cw) * u64::from(ch);
                let cells_usize = usize::try_from(cells).map_err(|_| {
                    DecodeError::out_of_range("subsampled plane area", "J.2", cells)
                })?;
                guard.charge(cells * 4)?;
                *dst = vec![0.0f32; cells_usize];
            }
            Some(p)
        } else {
            None
        };
        let mut planes = if subsampled {
            render::ColourPlanes {
                width,
                height,
                planes: [Vec::new(), Vec::new(), Vec::new()],
            }
        } else {
            render::ColourPlanes::zeros(width, height, guard)?
        };
        let mut sigma = render::SigmaPlanes::zeros(width, height, guard)?;

        let matrix_cache = render::DequantMatrixCache::new(&hf_params.matrices);
        let dequant = render::HfDequantParams {
            matrices: &matrix_cache,
            quant_bias: opsin(metadata).quant_bias,
            quant_bias_numerator: opsin(metadata).quant_bias_numerator,
            global_scale: vardct.quantizer.global_scale,
            x_qm_scale: header.x_qm_scale,
            b_qm_scale: header.b_qm_scale,
        };

        let (orders, histograms) = passes.split_pass(0)?;
        let lf_states: &[LfGroupState] = &lf_groups;
        let vb_buckets: &[Vec<HfVarblock>] = &group_varblocks;
        let outcomes: Vec<Mutex<Option<HfOutcome<'_>>>> =
            (0..num_groups_usize).map(|_| Mutex::new(None)).collect();
        let scatter_target = Mutex::new(ScatterTarget {
            planes: &mut planes,
            sub_planes: &mut sub_planes,
            ch_dims,
            sigma: &mut sigma,
        });
        let next = AtomicUsize::new(0);
        let workers = crate::parallel::worker_count(num_groups_usize, 1);
        let guard_snapshot = *guard;

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let mut decoder = histograms.clone();
                    let mut hf_coeffs = HfCoefficients::default();
                    let mut hf_scratch = crate::vardct::hf_coeff::HfDecodeScratch::default();
                    let mut render_scratch = render::VarblockRenderScratch::new();
                    let mut scatter_buf = GroupScatterBuf::default();
                    let mut budget = guard_snapshot;
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let (Some(&(lf_index, ref job)), Some(varblocks), Some(slot)) =
                            (hf_jobs.get(i), vb_buckets.get(i), outcomes.get(i))
                        else {
                            break;
                        };
                        let before = budget.charged();
                        let res = (|| -> Result<BitReader<'_>> {
                            hf_coeffs.reset_for(varblocks, &mut budget)?;
                            let mut reader =
                                BitReader::new(section_slice(codestream, base, toc, job.section)?);
                            crate::vardct::hf_coeff::decode_hf_group_subsampled_with_scratch(
                                &mut reader,
                                &job.params,
                                hshift,
                                vshift,
                                varblocks,
                                &orders,
                                &mut decoder,
                                &vardct.hf_block_ctx,
                                &mut hf_coeffs,
                                &mut hf_scratch,
                                &mut budget,
                            )?;
                            render_group_into_buf(
                                i as u64,
                                lf_index,
                                varblocks,
                                &hf_coeffs,
                                geometry,
                                lf_states,
                                &dequant,
                                filter,
                                hshift,
                                vshift,
                                &mut render_scratch,
                                &mut scatter_buf,
                            )?;
                            let mut target = scatter_target.lock().map_err(|_| {
                                unsupported("a poisoned scatter target", "18181-1 I.9")
                            })?;
                            scatter_buf_into_target(&scatter_buf, &mut target);
                            Ok(reader)
                        })();
                        let charged = budget.charged().saturating_sub(before);
                        if let Ok(mut s) = slot.lock() {
                            *s = Some((res, charged));
                        }
                    }
                });
            }
        });

        for ((_, job), slot) in hf_jobs.iter().zip(outcomes) {
            let (decoded, charged) = slot.into_inner().ok().flatten().unwrap_or_else(|| {
                (
                    Err(unsupported("a pass group no worker decoded", "18181-1 G.4")),
                    0,
                )
            });
            let mut reader = decoded?;
            guard.charge(charged)?;
            decode_group_channels(
                &mut reader,
                &mut ec_partial,
                &ec_selected,
                job.rect,
                global_tree.as_ref(),
                &job.ec_options,
                guard,
            )?;
        }

        // Release all HF/LF intermediate state before extra-channel finish and
        // Annex J restoration.
        drop(group_varblocks);
        drop(lf_groups);
        drop(passes);
        drop(hf_params);
        drop(global_tree);

        let extra = extra_channel_planes(
            ec_partial,
            &modular_options,
            header,
            metadata,
            geometry,
            &weights,
            guard,
        )?;
        (planes, sub_planes, sigma, extra)
    } else {
        // Multi-pass or single-section VarDCT: accumulate passes on flat-arena
        // `HfCoefficients`, then render via atomic work-stealing and drop all
        // group/LF state immediately before Annex J restoration.
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut groups: Vec<GroupState> = Vec::with_capacity(num_groups_usize);
        for group in 0..num_groups {
            let rect = geometry
                .group_rect(group)
                .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
            let lf_index =
                u64::from(rect.y0 / lf_dim) * u64::from(lf_groups_x) + u64::from(rect.x0 / lf_dim);
            let slot = usize::try_from(group).unwrap_or(usize::MAX);
            let varblocks = group_varblocks
                .get_mut(slot)
                .map(std::mem::take)
                .unwrap_or_default();
            let coefficients = HfCoefficients::new(&varblocks, guard)?;
            groups.push(GroupState {
                group,
                lf_index,
                varblocks,
                coefficients,
            });
        }
        drop(group_varblocks);

        let mut single_hf_scratch = crate::vardct::hf_coeff::HfDecodeScratch::default();
        for pass in 0..header.passes.num_passes {
            let ec_minshift = ec_pairs
                .iter()
                .find(|&&(_, last_pass)| last_pass == pass)
                .map_or(ec_maxshift, |&(downsample, _)| {
                    downsample.trailing_zeros() as i32
                });
            let ec_selected = pass_group_selection(
                &ec_partial,
                &PassSelection {
                    first_undecoded: ec_first_undecoded,
                    nb_meta: ec_nb_meta,
                    group_dim,
                    minshift: ec_minshift,
                    maxshift: ec_maxshift,
                },
                &ec_decoded_in_pass,
            );

            let mut hf_jobs: Vec<HfGroupJob> = Vec::new();
            for group in 0..num_groups {
                let rect = geometry
                    .group_rect(group)
                    .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
                let blocks_w = rect.width.div_ceil(8 << max_h) << max_h;
                let blocks_h = rect.height.div_ceil(8 << max_v) << max_v;
                let slot = usize::try_from(group).unwrap_or(usize::MAX);
                let state = groups
                    .get_mut(slot)
                    .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;

                let section = 2 + num_lf_groups + num_groups * u64::from(pass) + group;
                let group_params = HfGroupParams {
                    shift: header.passes.shift_for(pass),
                    blocks_w,
                    blocks_h,
                    num_hf_presets: hf_params.num_hf_presets,
                    lf_idx_is_zero: use_lf_frame,
                };
                let ec_options = ModularOptions {
                    stream_index: stream_index_of::modular_group(geometry, u64::from(pass), group)?,
                    ..modular_options
                };
                if !single {
                    hf_jobs.push(HfGroupJob {
                        rect,
                        section: usize::try_from(section).unwrap_or(0),
                        params: group_params,
                        ec_options,
                    });
                    continue;
                }
                let reader = &mut single_reader;
                let (orders, histograms) = passes.split_pass(pass as usize)?;
                crate::vardct::hf_coeff::decode_hf_group_subsampled_with_scratch(
                    reader,
                    &group_params,
                    hshift,
                    vshift,
                    &state.varblocks,
                    &orders,
                    histograms,
                    &vardct.hf_block_ctx,
                    &mut state.coefficients,
                    &mut single_hf_scratch,
                    guard,
                )?;
                decode_group_channels(
                    reader,
                    &mut ec_partial,
                    &ec_selected,
                    rect,
                    global_tree.as_ref(),
                    &ec_options,
                    guard,
                )?;
            }
            if !single {
                let (orders, histograms) = passes.split_pass(pass as usize)?;
                let outcomes = decode_hf_groups_threaded(
                    codestream,
                    base,
                    toc,
                    &hf_jobs,
                    &mut groups,
                    hshift,
                    vshift,
                    &orders,
                    histograms,
                    &vardct.hf_block_ctx,
                    guard,
                );
                for (job, (decoded, charged)) in hf_jobs.iter().zip(outcomes) {
                    let mut reader = decoded?;
                    guard.charge(charged)?;
                    decode_group_channels(
                        &mut reader,
                        &mut ec_partial,
                        &ec_selected,
                        job.rect,
                        global_tree.as_ref(),
                        &job.ec_options,
                        guard,
                    )?;
                }
            }
            for &i in &ec_selected {
                if let Some(slot) = ec_decoded_in_pass.get_mut(i) {
                    *slot = true;
                }
            }
            ec_maxshift = ec_minshift;
        }
        drop(passes);
        drop(global_tree);

        let extra = extra_channel_planes(
            ec_partial,
            &modular_options,
            header,
            metadata,
            geometry,
            &weights,
            guard,
        )?;

        let matrix_cache = render::DequantMatrixCache::new(&hf_params.matrices);
        let dequant = render::HfDequantParams {
            matrices: &matrix_cache,
            quant_bias: opsin(metadata).quant_bias,
            quant_bias_numerator: opsin(metadata).quant_bias_numerator,
            global_scale: vardct.quantizer.global_scale,
            x_qm_scale: header.x_qm_scale,
            b_qm_scale: header.b_qm_scale,
        };

        let mut sub_planes: Option<[Vec<f32>; 3]> = if subsampled {
            let mut p: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (dst, &(cw, ch)) in p.iter_mut().zip(&ch_dims) {
                let cells = u64::from(cw) * u64::from(ch);
                let cells_usize = usize::try_from(cells).map_err(|_| {
                    DecodeError::out_of_range("subsampled plane area", "J.2", cells)
                })?;
                guard.charge(cells * 4)?;
                *dst = vec![0.0f32; cells_usize];
            }
            Some(p)
        } else {
            None
        };
        let mut planes = if subsampled {
            render::ColourPlanes {
                width,
                height,
                planes: [Vec::new(), Vec::new(), Vec::new()],
            }
        } else {
            render::ColourPlanes::zeros(width, height, guard)?
        };
        let mut sigma = render::SigmaPlanes::zeros(width, height, guard)?;

        // Atomic work-stealing render + scatter across all groups (no rigid
        // wave barrier). First error in group order still wins.
        let lf_states: &[LfGroupState] = &lf_groups;
        let groups_slice: &[GroupState] = &groups;
        let workers = crate::parallel::worker_count(groups_slice.len(), 1);
        if workers <= 1 {
            let mut render_scratch = render::VarblockRenderScratch::new();
            let mut scatter_buf = GroupScatterBuf::default();
            let mut target = ScatterTarget {
                planes: &mut planes,
                sub_planes: &mut sub_planes,
                ch_dims,
                sigma: &mut sigma,
            };
            for state in groups_slice {
                render_group_into_buf(
                    state.group,
                    state.lf_index,
                    &state.varblocks,
                    &state.coefficients,
                    geometry,
                    lf_states,
                    &dequant,
                    filter,
                    hshift,
                    vshift,
                    &mut render_scratch,
                    &mut scatter_buf,
                )?;
                scatter_buf_into_target(&scatter_buf, &mut target);
            }
        } else {
            let results: Vec<Mutex<Option<Result<()>>>> =
                (0..groups_slice.len()).map(|_| Mutex::new(None)).collect();
            let scatter_target = Mutex::new(ScatterTarget {
                planes: &mut planes,
                sub_planes: &mut sub_planes,
                ch_dims,
                sigma: &mut sigma,
            });
            let next = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        let mut render_scratch = render::VarblockRenderScratch::new();
                        let mut scatter_buf = GroupScatterBuf::default();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let (Some(state), Some(slot)) = (groups_slice.get(i), results.get(i))
                            else {
                                break;
                            };
                            let res = (|| -> Result<()> {
                                render_group_into_buf(
                                    state.group,
                                    state.lf_index,
                                    &state.varblocks,
                                    &state.coefficients,
                                    geometry,
                                    lf_states,
                                    &dequant,
                                    filter,
                                    hshift,
                                    vshift,
                                    &mut render_scratch,
                                    &mut scatter_buf,
                                )?;
                                let mut target = scatter_target.lock().map_err(|_| {
                                    unsupported("a poisoned scatter target", "18181-1 I.9")
                                })?;
                                scatter_buf_into_target(&scatter_buf, &mut target);
                                Ok(())
                            })();
                            if let Ok(mut s) = slot.lock() {
                                *s = Some(res);
                            }
                        }
                    });
                }
            });
            for slot in results {
                let res = slot.into_inner().ok().flatten().unwrap_or_else(|| {
                    Err(unsupported("a group no worker rendered", "18181-1 I.9"))
                });
                res?;
            }
        }

        // Immediately release all HF coefficient arenas and LF group state
        // before Annex J restoration allocates its ping-pong scratch buffer.
        drop(groups);
        drop(lf_groups);
        drop(hf_params);
        (planes, sub_planes, sigma, extra)
    };

    // J.2: upsample any chroma-subsampled YCbCr planes to the frame's stored
    // size BEFORE Annex J restoration filters (18181-1 J.1, J.2).
    if let Some(sub) = sub_planes {
        let target = PlaneDims::new(width as usize, height as usize);
        let mut full: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for ((((dst, src), &(cw, ch)), &hs), &vs) in full
            .iter_mut()
            .zip(&sub)
            .zip(&ch_dims)
            .zip(&hshift)
            .zip(&vshift)
        {
            let src_dims = PlaneDims::new(cw as usize, ch as usize);
            *dst =
                crate::frame::upsampling::upsample_j2_plane(src, src_dims, hs, vs, target, guard)?;
        }
        planes.planes = full;
    }

    // ---- Annex J, then Annex K, then Annex L -----------------------------
    //
    // Clause 4 fixes this order: frame data (G), restoration filters (J),
    // image features (K), and "finally ... colour transforms as specified in
    // Annex L". K.3.2 repeats it from its own side.
    //
    // K.1 puts upsampling at the head of Annex K — the colour channels are
    // "first upsampled as specified in K.2", before the features are drawn on
    // top. So the J filters see the frame at its stored size and K.2 runs
    // between them and the patches. (The extra channels were upsampled when
    // their planes were built, for the same reason: K.3.2 blends against
    // them.)
    let mut extra = extra;
    render::apply_restoration(&mut planes, filter, &sigma)?;
    drop(sigma);
    upsample_colour(&mut planes, geometry, &weights, guard)?;
    render::apply_patches(&mut planes, &mut extra, &patches, references)?;
    render::apply_splines(&mut planes, &splines, &lf_chan_corr)?;
    // K.1: noise is the last image feature (after patches and splines), still
    // before Annex L's colour transforms, and still on the XYB planes.
    if let Some(noise_params) = &noise_params {
        render::apply_noise(
            &mut planes,
            noise_params,
            geometry,
            &lf_chan_corr,
            frame_seed.seed0(),
            guard,
        )?;
    }
    let pre_ct = if capture_pre_ct {
        Some(ReferenceFrame {
            origin_x: if header.have_crop { header.x0 } else { 0 },
            origin_y: if header.have_crop { header.y0 } else { 0 },
            width: planes.width,
            height: planes.height,
            planes: planes.planes.clone(),
            extra: extra.planes.clone(),
        })
    } else {
        None
    };

    // L.1:
    //   * `xyb_encoded`: apply L.2 inverse XYB -> linear sRGB, then primaries
    //     conversion and the signalled transfer function.
    //   * `!xyb_encoded && do_ycbcr`: apply L.3 Y'CbCr -> R'G'B' (already in
    //     the signalled transfer space).
    //   * `!xyb_encoded && !do_ycbcr`: IDCT samples are already directly in
    //     `metadata.colour_encoding` (e.g. 3-component Adobe RGB JPEG VarDCT)
    //     with no colour transform, offset, or transfer function to apply.
    if metadata.xyb_encoded {
        render::to_linear_srgb(&mut planes, &opsin_inverse(metadata));
        apply_transfer_function(&mut planes, metadata)?;
    } else if header.do_ycbcr {
        render::ycbcr_to_rgb(&mut planes);
    }

    Ok((assemble_float(planes, extra, metadata, geometry)?, pre_ct))
}

/// Renders one non-subsampled VarDCT group directly into a group-sized
/// `[X, Y, B]` tile (`tile_w * tile_h` samples per channel).
#[expect(
    clippy::too_many_arguments,
    reason = "fuses I.4 HF decode with per-varblock rendering directly into a reusable group tile"
)]
fn decode_and_render_group_into_tile(
    group: u64,
    lf_index: u64,
    reader: &mut BitReader<'_>,
    job_params: &crate::vardct::hf_coeff::HfGroupParams,
    varblocks: &[crate::vardct::hf_coeff::HfVarblock],
    orders: &crate::vardct::order::OrderLookup<'_>,
    entropy: &mut crate::vardct::hf_coeff::HfEntropy<'_>,
    model: &crate::vardct::block_ctx::HfBlockContext,
    geometry: &FrameGeometry,
    lf_groups: &[LfGroupState],
    dequant: &crate::vardct::render::HfDequantParams<'_>,
    hf_scratch: &mut crate::vardct::hf_coeff::HfDecodeScratch,
    render_scratch: &mut crate::vardct::render::VarblockRenderScratch,
    tile: &mut [Vec<f32>; 3],
    budget: &mut AllocGuard,
) -> Result<(usize, usize)> {
    let rect = geometry
        .group_rect(group)
        .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
    let lf_rect = geometry
        .lf_group_rect(lf_index)
        .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
    let lf_state = lf_groups
        .get(usize::try_from(lf_index).unwrap_or(usize::MAX))
        .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
    let origin_bx = (rect.x0 - lf_rect.x0) / 8;
    let origin_by = (rect.y0 - lf_rect.y0) / 8;
    let tile_w = rect.width as usize;
    let tile_h = rect.height as usize;
    let tile_len = tile_w.saturating_mul(tile_h);
    for plane in tile.iter_mut() {
        if plane.len() < tile_len {
            plane.resize(tile_len, 0.0);
        }
    }

    crate::vardct::hf_coeff::decode_and_render_hf_group_single_pass(
        reader,
        job_params,
        varblocks,
        orders,
        entropy,
        model,
        dequant,
        origin_bx,
        origin_by,
        [&lf_state.lf.x, &lf_state.lf.y, &lf_state.lf.b],
        |px, py| lf_state.cfl.at_pixel(px, py),
        hf_scratch,
        render_scratch,
        budget,
        |vb, samples| {
            let lx = (vb.bx * 8) as usize;
            let ly = (vb.by * 8) as usize;
            for (c, block) in samples.iter().enumerate() {
                let Some(dst_plane) = tile.get_mut(c) else {
                    continue;
                };
                let stride = block.cols();
                let copy_rows = block.rows().min(tile_h.saturating_sub(ly));
                let copy_cols = stride.min(tile_w.saturating_sub(lx));
                let src_slice = block.as_slice();
                if copy_cols == 8
                    && stride == 8
                    && copy_rows == 8
                    && src_slice.len() >= 64
                    && (ly + 7) * tile_w + lx + 8 <= dst_plane.len()
                {
                    #[expect(
                        clippy::indexing_slicing,
                        reason = "src_slice >= 64 and dst_plane >= (ly + 7) * tile_w + lx + 8 verified above"
                    )]
                    for r in 0..8 {
                        let s = r * 8;
                        let d = (ly + r) * tile_w + lx;
                        dst_plane[d..d + 8].copy_from_slice(&src_slice[s..s + 8]);
                    }
                } else {
                    for r in 0..copy_rows {
                        let src_start = r * stride;
                        let dst_start = (ly + r) * tile_w + lx;
                        if let (Some(src), Some(dst)) = (
                            src_slice.get(src_start..src_start + copy_cols),
                            dst_plane.get_mut(dst_start..dst_start + copy_cols),
                        ) {
                            dst.copy_from_slice(src);
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok((tile_w, tile_h))
}

/// Fused zero-barrier row-band VarDCT decoder emitting packed 8-bit sRGB row
/// bands directly into `on_rows`, overlapping `LfGroup`, `HfGlobal`, and
/// buffer setup across workers and running Phase A + halo copy + Phase B +
/// zero-copy band emit with no `Barrier` stalls.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "self-contained fused group-row VarDCT pipeline mirroring decode_vardct_frame"
)]
fn decode_vardct_rgb8_bands<E>(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    guard: &mut AllocGuard,
    on_rows: &mut impl FnMut(u32, u32, u32, u32, &mut Vec<u8>) -> std::result::Result<(), E>,
) -> Result<std::result::Result<StreamRgb8Outcome, E>> {
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, RwLock};

    use crate::frame::epf::{EpfScratch, epf_step_tile_windowed_with_scratch};
    use crate::frame::gaborish::{GaborKernel, gaborish_tile_windowed};
    use crate::vardct::cfl::CflFactors;
    use crate::vardct::dequant_matrix::{
        HfGlobalParams, RawMatrixContext, read_hf_global_params_with,
    };
    use crate::vardct::hf_coeff::{HfEntropy, HfGroupParams, HfPasses, HfVarblock, read_hf_passes};
    use crate::vardct::hf_meta::{place_varblocks, read_hf_metadata};
    use crate::vardct::lf::{dequantize_lf, read_lf_quant};
    use crate::vardct::quantizer::{read_lf_channel_dequantization, read_lf_global_vardct};
    use crate::vardct::render;

    let metadata = &headers.metadata;
    check_supported_vardct(header, metadata)?;

    let filter = &header.restoration_filter;
    let gab_kernels: Option<[GaborKernel; 3]> = if filter.gab {
        Some([
            GaborKernel::new(
                filter.gab_weights.weight1.first().copied().unwrap_or(0.0),
                filter.gab_weights.weight2.first().copied().unwrap_or(0.0),
            )?,
            GaborKernel::new(
                filter.gab_weights.weight1.get(1).copied().unwrap_or(0.0),
                filter.gab_weights.weight2.get(1).copied().unwrap_or(0.0),
            )?,
            GaborKernel::new(
                filter.gab_weights.weight1.get(2).copied().unwrap_or(0.0),
                filter.gab_weights.weight2.get(2).copied().unwrap_or(0.0),
            )?,
        ])
    } else {
        None
    };
    let epf_steps = crate::frame::epf_steps(filter.epf.iters);
    let r_gab: usize = usize::from(filter.gab);
    let r_epf: usize = epf_steps.iter().map(|s| s.read_margin()).sum();
    let halo = r_gab + r_epf;

    let gdim = geometry.group_dim() as usize;
    let width = geometry.width() as usize;
    let height = geometry.height() as usize;
    let groups_x = width.div_ceil(gdim);
    let groups_y = height.div_ceil(gdim);
    if groups_y > 1 && gdim <= 2 * halo {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }

    let modular_options = ModularOptions {
        stream_index: 0,
        bits_per_sample: metadata.bit_depth.bits_per_sample(),
        ..ModularOptions::level10()
    };

    // ---- 1. LfGlobal (section 0; no patches/splines/noise/extra channels) ---
    let (lf_dequant, vardct, global_tree) = {
        let mut reader = BitReader::new(section_slice(codestream, base, toc, 0)?);
        let lf_dequant = read_lf_channel_dequantization(&mut reader)?;
        let vardct = read_lf_global_vardct(&mut reader, guard)?;
        let have_global_tree = reader.read_bool()?;
        let global_tree = if have_global_tree {
            Some(read_global_tree(&mut reader, &modular_options, guard)?)
        } else {
            None
        };
        (lf_dequant, vardct, global_tree)
    };
    let multipliers = vardct.quantizer.lf_multipliers(&lf_dequant);
    let smoothing = header.flags.adaptive_lf_smoothing();

    // ---- 2. Overlap LfGroups + HfGlobal + DequantMatrixCache + band alloc ---
    const STRIP_ROWS: usize = 32;
    let num_lf_groups = geometry.num_lf_groups();
    let num_lf_usize = usize::try_from(num_lf_groups)
        .map_err(|_| unsupported("an oversized LF group grid", "18181-1 G.2"))?;
    let num_groups = geometry.num_groups();
    let num_groups_usize = usize::try_from(num_groups)
        .map_err(|_| unsupported("an oversized group grid", "18181-1 G.4"))?;

    let raw_cap_rows = gdim.min(height) + 2 * halo;
    let raw_plane_len = raw_cap_rows
        .checked_mul(width)
        .ok_or_else(|| DecodeError::out_of_range("row-band area", "I.9", raw_cap_rows as u64))?;
    let raw_slots = if groups_y > 1 { 2 } else { 1 };
    let max_out_rows = gdim + halo;
    let max_strips = max_out_rows.div_ceil(STRIP_ROWS).max(1);
    let strip_bytes = STRIP_ROWS
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| DecodeError::out_of_range("rgb8 strip size", "L.2", width as u64))?;
    let ring_count = if groups_y > 1 { 2 } else { 1 };

    // Pre-charge band and strip buffers on the main guard so worker allocations
    // remain strictly metered.
    guard.charge((raw_plane_len as u64).saturating_mul(12 * raw_slots as u64))?;
    guard.charge(
        (ring_count as u64)
            .saturating_mul(max_strips as u64)
            .saturating_mul(strip_bytes as u64),
    )?;
    let mut sigma_planes = render::SigmaPlanes::zeros(geometry.width(), geometry.height(), guard)?;

    type LfSetupOutcome = (Result<LfGroupState>, u64);
    type HfSetupOutcome = (Result<(HfGlobalParams, HfPasses)>, u64);
    type BandAllocBundle = ([RwLock<[Vec<f32>; 3]>; 2], Vec<Vec<Mutex<Vec<u8>>>>);

    let lf_slots: Vec<Mutex<Option<LfSetupOutcome>>> =
        (0..num_lf_usize).map(|_| Mutex::new(None)).collect();
    let hf_global_slot: Mutex<Option<HfSetupOutcome>> = Mutex::new(None);
    let alloc_slot: Mutex<Option<BandAllocBundle>> = Mutex::new(None);

    // Task layout: 0 = HfGlobal + DequantMatrixCache, 1..=num_lf = LfGroups,
    // num_lf + 1 = raw_bands + strip_rings allocation.
    let total_setup_tasks = num_lf_usize + 2;
    let next_setup = AtomicUsize::new(0);
    let setup_workers = crate::parallel::worker_count(total_setup_tasks, 1).max(1);
    let guard_snapshot = *guard;
    let global_tree_ref = global_tree.as_ref();
    let vardct_ref = &vardct;

    std::thread::scope(|scope| {
        for _ in 0..setup_workers {
            scope.spawn(|| {
                let mut budget = guard_snapshot;
                loop {
                    let task = next_setup.fetch_add(1, Ordering::Relaxed);
                    if task >= total_setup_tasks {
                        break;
                    }
                    if task == 0 {
                        let before = budget.charged();
                        let res = (|| -> Result<(HfGlobalParams, HfPasses)> {
                            let mut owned = BitReader::new(section_slice(
                                codestream,
                                base,
                                toc,
                                usize::try_from(1 + num_lf_groups).unwrap_or(0),
                            )?);
                            let raw_ctx = RawMatrixContext {
                                options: modular_options,
                                tree_source: tree_source(global_tree_ref, true),
                                geometry,
                            };
                            let params = read_hf_global_params_with(
                                &mut owned,
                                num_groups,
                                Some(&raw_ctx),
                                &mut budget,
                            )?;
                            let passes = read_hf_passes(
                                &mut owned,
                                header.passes.num_passes,
                                vardct_ref.hf_block_ctx.nb_block_ctx(),
                                params.num_hf_presets,
                                &mut budget,
                            )?;
                            Ok((params, passes))
                        })();
                        let charged = budget.charged().saturating_sub(before);
                        if let Ok(mut s) = hf_global_slot.lock() {
                            *s = Some((res, charged));
                        }
                    } else if task <= num_lf_usize {
                        let lf_i = task - 1;
                        let before = budget.charged();
                        let res = (|| -> Result<LfGroupState> {
                            let lf_index = lf_i as u64;
                            let rect = geometry.lf_group_rect(lf_index).ok_or_else(|| {
                                unsupported("an LF group index past the grid", "18181-1 G.2")
                            })?;
                            let mut reader =
                                BitReader::new(section_slice(codestream, base, toc, 1 + lf_i)?);
                            let mut options = ModularOptions {
                                stream_index: stream_index_of::lf_coefficients(geometry, lf_index)?,
                                ..modular_options
                            };
                            let quant = read_lf_quant(
                                &mut reader,
                                rect.width,
                                rect.height,
                                header.jpeg_upsampling,
                                &options,
                                tree_source(global_tree_ref, true),
                                &mut budget,
                            )?;
                            options.stream_index =
                                stream_index_of::hf_metadata(geometry, lf_index)?;
                            let meta = read_hf_metadata(
                                &mut reader,
                                rect.width,
                                rect.height,
                                &options,
                                tree_source(global_tree_ref, true),
                                &mut budget,
                            )?;
                            let placements = place_varblocks(
                                &meta.block_info,
                                rect.width.div_ceil(8),
                                rect.height.div_ceil(8),
                            )?;
                            let lf = dequantize_lf(
                                &quant,
                                &multipliers,
                                &vardct_ref.lf_chan_corr,
                                false,
                                false,
                            )?;
                            Ok(LfGroupState {
                                quant: Some(quant),
                                lf,
                                sharpness: meta.sharpness,
                                cfl: CflFactors::for_hf(
                                    &vardct_ref.lf_chan_corr,
                                    meta.x_from_y,
                                    meta.b_from_y,
                                ),
                                placements,
                            })
                        })();
                        let charged = budget.charged().saturating_sub(before);
                        if let Some(slot) = lf_slots.get(lf_i)
                            && let Ok(mut s) = slot.lock()
                        {
                            *s = Some((res, charged));
                        }
                    } else {
                        let raw_bands: [RwLock<[Vec<f32>; 3]>; 2] = [
                            RwLock::new([
                                vec![0.0f32; raw_plane_len],
                                vec![0.0f32; raw_plane_len],
                                vec![0.0f32; raw_plane_len],
                            ]),
                            RwLock::new(if raw_slots == 2 {
                                [
                                    vec![0.0f32; raw_plane_len],
                                    vec![0.0f32; raw_plane_len],
                                    vec![0.0f32; raw_plane_len],
                                ]
                            } else {
                                [Vec::new(), Vec::new(), Vec::new()]
                            }),
                        ];
                        let strip_rings: Vec<Vec<Mutex<Vec<u8>>>> = (0..ring_count)
                            .map(|_| {
                                (0..max_strips)
                                    .map(|_| Mutex::new(vec![0u8; strip_bytes]))
                                    .collect()
                            })
                            .collect();
                        if let Ok(mut s) = alloc_slot.lock() {
                            *s = Some((raw_bands, strip_rings));
                        }
                    }
                }
            });
        }
    });
    drop(global_tree);

    let mut lf_groups: Vec<LfGroupState> = Vec::with_capacity(num_lf_usize);
    for slot in lf_slots {
        let (res, charged) = slot.into_inner().ok().flatten().unwrap_or_else(|| {
            (
                Err(unsupported("an LF group no worker decoded", "18181-1 G.2")),
                0,
            )
        });
        guard.charge(charged)?;
        lf_groups.push(res?);
    }
    let (hf_res, hf_charged) = hf_global_slot
        .into_inner()
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            (
                Err(unsupported("HfGlobal no worker decoded", "18181-1 G.3")),
                0,
            )
        });
    guard.charge(hf_charged)?;
    let (hf_params, mut passes) = hf_res?;
    let matrix_cache = render::DequantMatrixCache::new(&hf_params.matrices);
    let (raw_bands, strip_rings) = alloc_slot
        .into_inner()
        .ok()
        .flatten()
        .ok_or_else(|| unsupported("band allocation did not complete", "18181-1 I.9"))?;

    let dequant = render::HfDequantParams {
        matrices: &matrix_cache,
        quant_bias: opsin(metadata).quant_bias,
        quant_bias_numerator: opsin(metadata).quant_bias_numerator,
        global_scale: vardct.quantizer.global_scale,
        x_qm_scale: header.x_qm_scale,
        b_qm_scale: header.b_qm_scale,
    };

    // Prepare optional LF smoothing buffers before entering the unified
    // post-setup scope so smoothing row bands and per-LF-group varblock
    // bucketing + sigma calculation share a single 4-worker thread pool.
    let mut smooth_planes = if smoothing {
        let gathered = gather_lf_frame(&lf_groups, geometry, guard)?;
        let out_planes = [
            gathered[0].samples.clone(),
            gathered[1].samples.clone(),
            gathered[2].samples.clone(),
        ];
        Some((gathered, out_planes))
    } else {
        None
    };

    type LfPostOutcome = (
        Vec<(usize, Vec<HfVarblock>)>,
        bool,
        Option<(usize, usize, usize, usize, Vec<f32>, Vec<f32>)>,
    );
    let post_slots: Vec<Mutex<Option<Result<LfPostOutcome>>>> =
        (0..num_lf_usize).map(|_| Mutex::new(None)).collect();
    let group_dim_u32 = geometry.group_dim();
    let groups_x_u32 = geometry.width().div_ceil(group_dim_u32);
    let want_sigma = filter.epf.iters > 0;
    let lf_ref: &[LfGroupState] = &lf_groups;
    let dequant_ref = &dequant;
    let next_post = AtomicUsize::new(0);
    let post_workers = crate::parallel::worker_count(num_lf_usize.max(4), 1).max(1);
    let mult_arr = [multipliers.x(), multipliers.y(), multipliers.b()];

    let run_post_lf = |lf_i: usize| -> Result<LfPostOutcome> {
        let state = lf_ref
            .get(lf_i)
            .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
        let lf_rect = geometry
            .lf_group_rect(lf_i as u64)
            .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
        let gx0 = (lf_rect.x0 / group_dim_u32) as usize;
        let gy0 = (lf_rect.y0 / group_dim_u32) as usize;
        let lgx = (lf_rect.width.div_ceil(group_dim_u32)) as usize;
        let lgy = (lf_rect.height.div_ceil(group_dim_u32)) as usize;
        let local_count = lgx.saturating_mul(lgy);
        let mut local_buckets: Vec<Vec<HfVarblock>> =
            (0..local_count).map(|_| Vec::new()).collect();
        let mut overflow = false;

        let ox = (lf_rect.x0 / 8) as usize;
        let oy = (lf_rect.y0 / 8) as usize;
        let lf_bw = lf_rect.width.div_ceil(8) as usize;
        let lf_bh = lf_rect.height.div_ceil(8) as usize;
        let mut sig_sub = if want_sigma {
            vec![0.0f32; lf_bw.saturating_mul(lf_bh)]
        } else {
            Vec::new()
        };
        let mut skip_sub = if want_sigma {
            vec![0.0f32; lf_bw.saturating_mul(lf_bh)]
        } else {
            Vec::new()
        };

        for p in &state.placements {
            let (x, y) = (p.position.bx(), p.position.by());
            let (rows, cols) = p.transform.block_dims();
            let gx_u32 = (lf_rect.x0 + x * 8) / group_dim_u32;
            let gy_u32 = (lf_rect.y0 + y * 8) / group_dim_u32;
            let gx = gx_u32 as usize;
            let gy = gy_u32 as usize;
            let origin_bx = (gx_u32 * group_dim_u32 - lf_rect.x0) / 8;
            let origin_by = (gy_u32 * group_dim_u32 - lf_rect.y0) / 8;
            let vbx = x - origin_bx;
            let vby = y - origin_by;
            if (vbx as usize + cols) * 8 > gdim || (vby as usize + rows) * 8 > gdim {
                overflow = true;
            }
            let local_idx = (gy.saturating_sub(gy0)) * lgx + gx.saturating_sub(gx0);
            if let Some(bucket) = local_buckets.get_mut(local_idx) {
                bucket.push(HfVarblock {
                    bx: vbx,
                    by: vby,
                    transform: p.transform,
                    hf_mul: p.hf_mul,
                    qdc: state
                        .quant
                        .as_ref()
                        .map_or([0; 3], |q| [q.x.get(x, y), q.y.get(x, y), q.b.get(x, y)]),
                });
            }

            if want_sigma {
                let vb_sigma = render::varblock_epf_sigma(
                    dequant_ref,
                    p.hf_mul,
                    sharpness_at(&state.sharpness, x, y),
                    filter,
                )?;
                if rows == 1 && cols == 1 {
                    let idx = (y as usize) * lf_bw + (x as usize);
                    if let (Some(ss), Some(sk)) = (sig_sub.get_mut(idx), skip_sub.get_mut(idx)) {
                        *ss = vb_sigma;
                        *sk = vb_sigma;
                    }
                } else {
                    let (block_rows, block_cols) = (small(rows), small(cols));
                    for dy in 0..block_rows {
                        let row_off = ((y + dy) as usize) * lf_bw;
                        for dx in 0..block_cols {
                            let s = if dx == 0 && dy == 0 {
                                vb_sigma
                            } else {
                                render::varblock_epf_sigma(
                                    dequant_ref,
                                    p.hf_mul,
                                    sharpness_at(&state.sharpness, x + dx, y + dy),
                                    filter,
                                )?
                            };
                            let idx = row_off + (x + dx) as usize;
                            if let (Some(ss), Some(sk)) =
                                (sig_sub.get_mut(idx), skip_sub.get_mut(idx))
                            {
                                *ss = s;
                                *sk = vb_sigma;
                            }
                        }
                    }
                }
            }
        }

        let mut mapped = Vec::with_capacity(local_count);
        for (li, bucket) in local_buckets.into_iter().enumerate() {
            if !bucket.is_empty() {
                let gx = gx0 + (li % lgx);
                let gy = gy0 + (li / lgx);
                let group_idx = gy * (groups_x_u32 as usize) + gx;
                mapped.push((group_idx, bucket));
            }
        }
        let sigma_opt = if want_sigma {
            Some((ox, oy, lf_bw, lf_bh, sig_sub, skip_sub))
        } else {
            None
        };
        Ok((mapped, overflow, sigma_opt))
    };

    let drain_post_lf = || {
        loop {
            let lf_i = next_post.fetch_add(1, Ordering::Relaxed);
            if lf_i >= num_lf_usize {
                break;
            }
            let res = run_post_lf(lf_i);
            if let Some(slot) = post_slots.get(lf_i)
                && let Ok(mut s) = slot.lock()
            {
                *s = Some(res);
            }
        }
    };

    std::thread::scope(|scope| {
        let mut spawned = 0usize;
        if let Some((ref gathered, ref mut out_planes)) = smooth_planes {
            let lf_w = gathered[0].width as usize;
            let lf_h = gathered[0].height as usize;
            if lf_w >= 3 && lf_h >= 3 {
                let interior_rows = lf_h - 2;
                let smooth_bands = post_workers.min(interior_rows);
                let band_rows = interior_rows.div_ceil(smooth_bands);
                let chunk_elems = band_rows * lf_w;
                let inner_start = lf_w;
                let inner_end = (lf_h - 1) * lf_w;
                let [ox_all, oy_all, ob_all] = out_planes;
                if let (Some(ox_in), Some(oy_in), Some(ob_in)) = (
                    ox_all.get_mut(inner_start..inner_end),
                    oy_all.get_mut(inner_start..inner_end),
                    ob_all.get_mut(inner_start..inner_end),
                ) {
                    let gx = gathered[0].samples.as_slice();
                    let gy = gathered[1].samples.as_slice();
                    let gb = gathered[2].samples.as_slice();
                    let drain_ref = &drain_post_lf;
                    for (i, ((ox_c, oy_c), ob_c)) in ox_in
                        .chunks_mut(chunk_elems)
                        .zip(oy_in.chunks_mut(chunk_elems))
                        .zip(ob_in.chunks_mut(chunk_elems))
                        .enumerate()
                    {
                        let y_start = 1 + i * band_rows;
                        spawned += 1;
                        scope.spawn(move || {
                            jpxl_core::lf_smoothing::adaptive_smooth_lf_band(
                                gx, gy, gb, lf_w, y_start, ox_c, oy_c, ob_c, mult_arr,
                            );
                            drain_ref();
                        });
                    }
                }
            }
        }
        let extra_workers = post_workers.min(num_lf_usize).saturating_sub(spawned);
        let drain_ref = &drain_post_lf;
        for _ in 0..extra_workers {
            scope.spawn(move || {
                drain_ref();
            });
        }
    });

    if let Some((gathered, [ox, oy, ob])) = smooth_planes {
        let w_lf = gathered[0].width;
        let h_lf = gathered[0].height;
        let smoothed = [
            crate::vardct::lf::DequantPlane {
                width: w_lf,
                height: h_lf,
                samples: ox,
            },
            crate::vardct::lf::DequantPlane {
                width: w_lf,
                height: h_lf,
                samples: oy,
            },
            crate::vardct::lf::DequantPlane {
                width: w_lf,
                height: h_lf,
                samples: ob,
            },
        ];
        scatter_lf_frame(&mut lf_groups, geometry, &smoothed)?;
    }

    let mut group_varblocks: Vec<Vec<HfVarblock>> = vec![Vec::new(); num_groups_usize];
    for slot in post_slots {
        let res = slot
            .into_inner()
            .ok()
            .flatten()
            .unwrap_or_else(|| Err(unsupported("LF post-setup missing", "18181-1 G.2")))?;
        let (mapped, overflow, sigma_opt) = res;
        if overflow {
            return Ok(Ok(StreamRgb8Outcome::Fallback));
        }
        for (group_idx, bucket) in mapped {
            if let Some(dst) = group_varblocks.get_mut(group_idx) {
                *dst = bucket;
            }
        }
        if let Some((ox, oy, lf_bw, lf_bh, sig_sub, skip_sub)) = sigma_opt {
            let copy_w = lf_bw.min(sigma_planes.blocks_x.saturating_sub(ox));
            let copy_h = lf_bh.min(sigma_planes.blocks_y.saturating_sub(oy));
            let bx_stride = sigma_planes.blocks_x;
            for r in 0..copy_h {
                let s_off = r * lf_bw;
                let d_off = (oy + r) * bx_stride + ox;
                if let (Some(src), Some(dst)) = (
                    sig_sub.get(s_off..s_off + copy_w),
                    sigma_planes.sigma.get_mut(d_off..d_off + copy_w),
                ) {
                    dst.copy_from_slice(src);
                }
                if let (Some(src), Some(dst)) = (
                    skip_sub.get(s_off..s_off + copy_w),
                    sigma_planes.varblock_sigma.get_mut(d_off..d_off + copy_w),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    let sig_field_opt = if filter.epf.iters > 0 {
        Some(sigma_planes.field()?)
    } else {
        None
    };

    let lf_dim = geometry.group_dim() * 8;
    let lf_groups_x = geometry.width().div_ceil(lf_dim);
    let mut hf_jobs: Vec<(u64, HfGroupJob)> = Vec::with_capacity(num_groups_usize);
    for group in 0..num_groups {
        let rect = geometry
            .group_rect(group)
            .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
        let lf_index =
            u64::from(rect.y0 / lf_dim) * u64::from(lf_groups_x) + u64::from(rect.x0 / lf_dim);
        let blocks_w = rect.width.div_ceil(8);
        let blocks_h = rect.height.div_ceil(8);
        let section = 2 + num_lf_groups + group;
        hf_jobs.push((
            lf_index,
            HfGroupJob {
                rect,
                section: usize::try_from(section).unwrap_or(0),
                params: HfGroupParams {
                    shift: header.passes.shift_for(0),
                    blocks_w,
                    blocks_h,
                    num_hf_presets: hf_params.num_hf_presets,
                    lf_idx_is_zero: false,
                },
                ec_options: modular_options,
            },
        ));
    }

    // Per-band geometry precomputed once for the zero-barrier dependency graph.
    #[derive(Clone, Copy)]
    struct BandGeom {
        keep: usize,
        raw_y0: usize,
        raw_h: usize,
        out_y0: usize,
        out_y1: usize,
        num_strips: usize,
    }
    let band_geoms: Vec<BandGeom> = (0..groups_y)
        .map(|gy| {
            let gy_y0 = gy * gdim;
            let gy_y1 = (gy_y0 + gdim).min(height);
            let keep = if gy == 0 { 0 } else { (2 * halo).min(gy_y0) };
            let out_y0 = if gy == 0 {
                0
            } else {
                gy_y0.saturating_sub(halo)
            };
            let out_y1 = if gy + 1 == groups_y {
                height
            } else {
                gy_y1.saturating_sub(halo)
            };
            let out_rows = out_y1.saturating_sub(out_y0);
            BandGeom {
                keep,
                raw_y0: gy_y0 - keep,
                raw_h: keep + (gy_y1 - gy_y0),
                out_y0,
                out_y1,
                num_strips: out_rows.div_ceil(STRIP_ROWS),
            }
        })
        .collect();

    let opsin_inv = opsin_inverse(metadata);
    let (orders, histograms) = passes.split_pass(0)?;
    let histograms_ref: &jpxl_entropy::SymbolDecoder = &*histograms;
    let dims = PlaneDims::new(width, height);
    let lf_states: &[LfGroupState] = &lf_groups;
    let vb_buckets: &[Vec<HfVarblock>] = &group_varblocks;
    let hf_jobs_ref: &[(u64, HfGroupJob)] = &hf_jobs;

    type Rgb8RowCallback<'a, E> =
        &'a mut dyn FnMut(u32, u32, u32, u32, &mut Vec<u8>) -> std::result::Result<(), E>;

    let workers = crate::parallel::worker_count(groups_x.max(max_strips), 1).max(1);
    let a_next: Vec<AtomicUsize> = (0..groups_y).map(|_| AtomicUsize::new(0)).collect();
    let a_rem: Vec<AtomicUsize> = (0..groups_y).map(|_| AtomicUsize::new(groups_x)).collect();
    let halo_state: Vec<AtomicU8> = (0..groups_y)
        .map(|gy| AtomicU8::new(if gy == 0 || halo == 0 { 2 } else { 0 }))
        .collect();
    let b_next: Vec<AtomicUsize> = (0..groups_y).map(|_| AtomicUsize::new(0)).collect();
    let b_rem: Vec<AtomicUsize> = band_geoms
        .iter()
        .map(|bg| AtomicUsize::new(bg.num_strips))
        .collect();
    let next_emit_gy = AtomicUsize::new(0);
    let done_bands = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let total_charged = AtomicU64::new(0);
    let first_error: Mutex<Option<(usize, DecodeError)>> = Mutex::new(None);
    let loop_guard_snapshot = *guard;
    let mut sink_err: Option<E> = None;

    // ---- 3. Zero-barrier atomic VarDCT row-band pipeline --------------------
    let run_worker = |worker_id: usize,
                      mut on_rows_slot: Option<Rgb8RowCallback<'_, E>>,
                      mut sink_err_slot: Option<&mut Option<E>>| {
        let mut fallback_decoder = if histograms_ref.is_plain_ans() {
            None
        } else {
            Some(histograms_ref.clone())
        };
        let mut hf_scratch = crate::vardct::hf_coeff::HfDecodeScratch::default();
        let mut render_scratch = render::VarblockRenderScratch::new();
        let mut epf_scratch = EpfScratch::default();
        let mut tile: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut budget = loop_guard_snapshot;

        const TILE_W: usize = 1024;
        let max_strip_in_rows = STRIP_ROWS + 2 * halo;
        let tile_cap_w = width.min(TILE_W + 2 * halo);
        let scratch_len = if halo > 0 {
            max_strip_in_rows.saturating_mul(tile_cap_w)
        } else {
            0
        };
        let mut buf_a: [Vec<f32>; 3] = [
            vec![0.0f32; scratch_len],
            vec![0.0f32; scratch_len],
            vec![0.0f32; scratch_len],
        ];
        let mut buf_b: [Vec<f32>; 3] = [
            vec![0.0f32; scratch_len],
            vec![0.0f32; scratch_len],
            vec![0.0f32; scratch_len],
        ];

        loop {
            if abort.load(Ordering::Acquire) {
                break;
            }

            // Worker 0 drains any completed bands via zero-copy `Vec<u8>` swap.
            if worker_id == 0 {
                while !abort.load(Ordering::Acquire) {
                    let egy = next_emit_gy.load(Ordering::Acquire);
                    if egy >= groups_y {
                        break;
                    }
                    if b_rem
                        .get(egy)
                        .is_none_or(|r| r.load(Ordering::Acquire) != 0)
                    {
                        break;
                    }
                    if let (Some(bg), Some(ring)) =
                        (band_geoms.get(egy), strip_rings.get(egy % ring_count))
                    {
                        for s in 0..bg.num_strips {
                            let sy0 = bg.out_y0 + s * STRIP_ROWS;
                            let sy1 = (sy0 + STRIP_ROWS).min(bg.out_y1);
                            let sh = sy1 - sy0;
                            if let Some(strip_mutex) = ring.get(s)
                                && let Ok(mut strip_out) = strip_mutex.lock()
                                && let Some(cb) = on_rows_slot.as_deref_mut()
                                && let Err(e) = cb(
                                    geometry.width(),
                                    geometry.height(),
                                    u32::try_from(sy0).unwrap_or(u32::MAX),
                                    u32::try_from(sh).unwrap_or(u32::MAX),
                                    &mut strip_out,
                                )
                            {
                                if let Some(se) = sink_err_slot.as_deref_mut() {
                                    *se = Some(e);
                                }
                                abort.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }
                    next_emit_gy.store(egy + 1, Ordering::Release);
                }
                if abort.load(Ordering::Acquire) || next_emit_gy.load(Ordering::Acquire) >= groups_y
                {
                    break;
                }
            } else if done_bands.load(Ordering::Acquire) >= groups_y {
                break;
            }

            let emit_gy = next_emit_gy.load(Ordering::Acquire);
            let win_end = (emit_gy + 2).min(groups_y);
            let mut did_work = false;

            // Priority 1: Phase B strips of oldest ready band (frees raw_band
            // slot & feeds emit immediately).
            for gy in emit_gy..win_end {
                let Some(bg) = band_geoms.get(gy) else {
                    break;
                };
                if a_rem
                    .get(gy)
                    .is_some_and(|r| r.load(Ordering::Acquire) == 0)
                    && halo_state
                        .get(gy)
                        .is_some_and(|h| h.load(Ordering::Acquire) == 2)
                    && let Some(bn) = b_next.get(gy)
                    && bn.load(Ordering::Relaxed) < bg.num_strips
                {
                    let s = bn.fetch_add(1, Ordering::Relaxed);
                    if s < bg.num_strips {
                        did_work = true;
                        if let (Some(raw_slot), Some(ring)) =
                            (raw_bands.get(gy & 1), strip_rings.get(gy % ring_count))
                            && let Ok(raw_guard) = raw_slot.read()
                            && let Some(strip_mutex) = ring.get(s)
                            && let Ok(mut strip_out) = strip_mutex.lock()
                        {
                            let sy0 = bg.out_y0 + s * STRIP_ROWS;
                            let sy1 = (sy0 + STRIP_ROWS).min(bg.out_y1);
                            let sh = sy1 - sy0;
                            let out_bytes = sh * width * 3;
                            if strip_out.len() != out_bytes {
                                strip_out.resize(out_bytes, 0);
                            }
                            let raw_refs: [&[f32]; 3] = raw_guard.each_ref().map(Vec::as_slice);
                            let dst_rgb = strip_out.as_mut_slice();

                            if gab_kernels.is_none() && epf_steps.is_empty() {
                                let start = (sy0 - bg.raw_y0) * width;
                                let end = start + sh * width;
                                if let (Some(rx), Some(ry), Some(rb)) = (
                                    raw_refs[0].get(start..end),
                                    raw_refs[1].get(start..end),
                                    raw_refs[2].get(start..end),
                                ) {
                                    opsin_inv.xyb_to_srgb_u8_interleaved(rx, ry, rb, dst_rgb);
                                }
                            } else {
                                let mut tx0 = 0usize;
                                while tx0 < width {
                                    let tx1 = (tx0 + TILE_W).min(width);
                                    let tw = tx1 - tx0;
                                    let mut cur_buf: u8 = 0;
                                    let mut cur_x0 = 0usize;
                                    let mut cur_y0 = bg.raw_y0;
                                    let mut cur_w = width;
                                    let mut cur_h = bg.raw_h;
                                    let mut rem_margin = halo;

                                    if let Some(kernels) = &gab_kernels {
                                        rem_margin = rem_margin.saturating_sub(1);
                                        let nx0 = tx0.saturating_sub(rem_margin);
                                        let nx1 = (tx1 + rem_margin).min(width);
                                        let ny0 = sy0.saturating_sub(rem_margin);
                                        let ny1 = (sy1 + rem_margin).min(height);
                                        for (c, kernel) in kernels.iter().enumerate() {
                                            if let (Some(src), Some(dst)) =
                                                (raw_refs.get(c), buf_a.get_mut(c))
                                            {
                                                gaborish_tile_windowed(
                                                    src,
                                                    cur_x0,
                                                    cur_y0,
                                                    cur_w,
                                                    cur_h,
                                                    dst,
                                                    dims,
                                                    kernel,
                                                    nx0..nx1,
                                                    ny0..ny1,
                                                );
                                            }
                                        }
                                        cur_buf = 1;
                                        cur_x0 = nx0;
                                        cur_y0 = ny0;
                                        cur_w = nx1 - nx0;
                                        cur_h = ny1 - ny0;
                                    }

                                    if let Some(ref field) = sig_field_opt {
                                        for &epf_step in epf_steps {
                                            rem_margin =
                                                rem_margin.saturating_sub(epf_step.read_margin());
                                            let nx0 = tx0.saturating_sub(rem_margin);
                                            let nx1 = (tx1 + rem_margin).min(width);
                                            let ny0 = sy0.saturating_sub(rem_margin);
                                            let ny1 = (sy1 + rem_margin).min(height);
                                            match cur_buf {
                                                0 => {
                                                    epf_step_tile_windowed_with_scratch(
                                                        epf_step,
                                                        raw_refs,
                                                        cur_x0,
                                                        cur_y0,
                                                        cur_w,
                                                        cur_h,
                                                        buf_a.each_mut().map(Vec::as_mut_slice),
                                                        dims,
                                                        &filter.epf,
                                                        field,
                                                        nx0..nx1,
                                                        ny0..ny1,
                                                        &mut epf_scratch,
                                                    );
                                                    cur_buf = 1;
                                                }
                                                1 => {
                                                    epf_step_tile_windowed_with_scratch(
                                                        epf_step,
                                                        buf_a.each_ref().map(Vec::as_slice),
                                                        cur_x0,
                                                        cur_y0,
                                                        cur_w,
                                                        cur_h,
                                                        buf_b.each_mut().map(Vec::as_mut_slice),
                                                        dims,
                                                        &filter.epf,
                                                        field,
                                                        nx0..nx1,
                                                        ny0..ny1,
                                                        &mut epf_scratch,
                                                    );
                                                    cur_buf = 2;
                                                }
                                                _ => {
                                                    epf_step_tile_windowed_with_scratch(
                                                        epf_step,
                                                        buf_b.each_ref().map(Vec::as_slice),
                                                        cur_x0,
                                                        cur_y0,
                                                        cur_w,
                                                        cur_h,
                                                        buf_a.each_mut().map(Vec::as_mut_slice),
                                                        dims,
                                                        &filter.epf,
                                                        field,
                                                        nx0..nx1,
                                                        ny0..ny1,
                                                        &mut epf_scratch,
                                                    );
                                                    cur_buf = 1;
                                                }
                                            }
                                            cur_x0 = nx0;
                                            cur_y0 = ny0;
                                            cur_w = nx1 - nx0;
                                            cur_h = ny1 - ny0;
                                        }
                                    }

                                    let fin: [&[f32]; 3] = match cur_buf {
                                        1 => buf_a.each_ref().map(Vec::as_slice),
                                        2 => buf_b.each_ref().map(Vec::as_slice),
                                        _ => raw_refs,
                                    };
                                    if tw == width && cur_w == width && cur_x0 == 0 {
                                        let n_px = sh * width;
                                        let off = (sy0 - cur_y0) * width;
                                        if let (Some(fx), Some(fy), Some(fb)) = (
                                            fin[0].get(off..off + n_px),
                                            fin[1].get(off..off + n_px),
                                            fin[2].get(off..off + n_px),
                                        ) {
                                            opsin_inv
                                                .xyb_to_srgb_u8_interleaved(fx, fy, fb, dst_rgb);
                                        }
                                    } else {
                                        for r in 0..sh {
                                            let src_off =
                                                (sy0 + r - cur_y0) * cur_w + (tx0 - cur_x0);
                                            let dst_off = (r * width + tx0) * 3;
                                            if let (Some(fx), Some(fy), Some(fb), Some(d)) = (
                                                fin[0].get(src_off..src_off + tw),
                                                fin[1].get(src_off..src_off + tw),
                                                fin[2].get(src_off..src_off + tw),
                                                dst_rgb.get_mut(dst_off..dst_off + tw * 3),
                                            ) {
                                                opsin_inv.xyb_to_srgb_u8_interleaved(fx, fy, fb, d);
                                            }
                                        }
                                    }
                                    tx0 = tx1;
                                }
                            }
                        }
                        if let Some(br) = b_rem.get(gy)
                            && br.fetch_sub(1, Ordering::AcqRel) == 1
                        {
                            done_bands.fetch_add(1, Ordering::Release);
                        }
                        break;
                    }
                }
            }
            if did_work {
                continue;
            }

            // Priority 2: halo copy for a band whose predecessor finished Phase A
            // and whose target `raw_bands[gy & 1]` slot is free.
            for gy in emit_gy..win_end {
                if gy == 0 {
                    continue;
                }
                let slot_free = gy < 2
                    || (b_rem
                        .get(gy - 2)
                        .is_some_and(|r| r.load(Ordering::Acquire) == 0)
                        && halo_state
                            .get(gy - 1)
                            .is_some_and(|h| h.load(Ordering::Acquire) == 2));
                let prev_ready = a_rem
                    .get(gy - 1)
                    .is_some_and(|r| r.load(Ordering::Acquire) == 0)
                    && halo_state
                        .get(gy - 1)
                        .is_some_and(|h| h.load(Ordering::Acquire) == 2);
                if slot_free
                    && prev_ready
                    && let Some(hs) = halo_state.get(gy)
                    && hs
                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                {
                    did_work = true;
                    if let (Some(prev_bg), Some(cur_bg), Some(src_slot), Some(dst_slot)) = (
                        band_geoms.get(gy - 1),
                        band_geoms.get(gy),
                        raw_bands.get((gy - 1) & 1),
                        raw_bands.get(gy & 1),
                    ) && let (Ok(src_guard), Ok(mut dst_guard)) =
                        (src_slot.read(), dst_slot.write())
                    {
                        let src_start = (prev_bg.raw_h - cur_bg.keep) * width;
                        let copy_len = cur_bg.keep * width;
                        for (dst_plane, src_plane) in dst_guard.iter_mut().zip(src_guard.iter()) {
                            if let (Some(s), Some(d)) = (
                                src_plane.get(src_start..src_start + copy_len),
                                dst_plane.get_mut(..copy_len),
                            ) {
                                d.copy_from_slice(s);
                            }
                        }
                    }
                    hs.store(2, Ordering::Release);
                    break;
                }
            }
            if did_work {
                continue;
            }

            // Priority 3: Phase A group decode+render for any band in the 2-band
            // window whose `raw_bands[gy & 1]` slot is free.
            for gy in emit_gy..win_end {
                let slot_free = gy < 2
                    || (b_rem
                        .get(gy - 2)
                        .is_some_and(|r| r.load(Ordering::Acquire) == 0)
                        && halo_state
                            .get(gy - 1)
                            .is_some_and(|h| h.load(Ordering::Acquire) == 2));
                if !slot_free {
                    continue;
                }
                let Some(an) = a_next.get(gy) else {
                    break;
                };
                if an.load(Ordering::Relaxed) >= groups_x {
                    continue;
                }
                let gx = an.fetch_add(1, Ordering::Relaxed);
                if gx >= groups_x {
                    continue;
                }
                did_work = true;
                let group_idx = gy * groups_x + gx;
                let (Some(&(lf_index, ref job)), Some(varblocks), Some(bg)) = (
                    hf_jobs_ref.get(group_idx),
                    vb_buckets.get(group_idx),
                    band_geoms.get(gy),
                ) else {
                    break;
                };
                let before = budget.charged();
                let res = (|| -> Result<()> {
                    let mut reader =
                        BitReader::new(section_slice(codestream, base, toc, job.section)?);
                    let mut entropy = if let Some(plain) = histograms_ref.plain_ans_stream() {
                        HfEntropy::Plain(plain)
                    } else if let Some(gen_dec) = fallback_decoder.as_mut() {
                        HfEntropy::General(gen_dec)
                    } else {
                        return Err(unsupported("missing HF entropy decoder", "18181-1 I.4"));
                    };
                    let (tile_w, tile_h) = decode_and_render_group_into_tile(
                        group_idx as u64,
                        lf_index,
                        &mut reader,
                        &job.params,
                        varblocks,
                        &orders,
                        &mut entropy,
                        &vardct.hf_block_ctx,
                        geometry,
                        lf_states,
                        &dequant,
                        &mut hf_scratch,
                        &mut render_scratch,
                        &mut tile,
                        &mut budget,
                    )?;
                    let dst_x0 = job.rect.x0 as usize;
                    let raw_slot = raw_bands
                        .get(gy & 1)
                        .ok_or_else(|| unsupported("invalid row-band slot", "18181-1 I.9"))?;
                    let mut raw_guard = raw_slot
                        .write()
                        .map_err(|_| unsupported("a poisoned row-band buffer", "18181-1 I.9"))?;
                    for (dst_plane, src_plane) in raw_guard.iter_mut().zip(&tile) {
                        for r in 0..tile_h {
                            let src_off = r * tile_w;
                            let dst_off = (bg.keep + r) * width + dst_x0;
                            if let (Some(s), Some(d)) = (
                                src_plane.get(src_off..src_off + tile_w),
                                dst_plane.get_mut(dst_off..dst_off + tile_w),
                            ) {
                                d.copy_from_slice(s);
                            }
                        }
                    }
                    Ok(())
                })();
                let charged = budget.charged().saturating_sub(before);
                match res {
                    Ok(()) => {
                        total_charged.fetch_add(charged, Ordering::Relaxed);
                        if let Some(ar) = a_rem.get(gy) {
                            ar.fetch_sub(1, Ordering::Release);
                        }
                    }
                    Err(err) => {
                        if let Ok(mut fe) = first_error.lock()
                            && fe.as_ref().is_none_or(|&(idx, _)| group_idx < idx)
                        {
                            *fe = Some((group_idx, err));
                        }
                        abort.store(true, Ordering::Release);
                        break;
                    }
                }
                break;
            }
            if !did_work {
                std::thread::yield_now();
            }
        }
    };

    std::thread::scope(|scope| {
        for wid in 1..workers {
            scope.spawn(move || {
                run_worker(wid, None, None);
            });
        }
        run_worker(0, Some(on_rows), Some(&mut sink_err));
    });

    if let Ok(mut fe) = first_error.lock()
        && let Some((_, err)) = fe.take()
    {
        return Err(err);
    }
    if let Some(err) = sink_err {
        return Ok(Err(err));
    }
    guard.charge(total_charged.load(Ordering::Relaxed))?;

    Ok(Ok(StreamRgb8Outcome::Streamed {
        width: geometry.width(),
        height: geometry.height(),
    }))
}

/// Zero-barrier streaming Modular 8-bit RGB band decoder.
///
/// Decodes multi-group single-pass lossless RGB Modular frames whose global
/// transforms are strictly tile-local (`kRCT`, or non-delta zero-predictor
/// `kPalette`), applying global inverse transforms in L2 cache per group tile
/// and emitting 256-row packed RGB8 bands directly into `on_rows` without
/// materializing full-frame `i32` planes.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "self-contained streaming Modular band pipeline mirroring decode_modular_frame"
)]
fn decode_modular_rgb8_bands<E>(
    codestream: &[u8],
    base: usize,
    toc: &Toc,
    geometry: &FrameGeometry,
    header: &FrameHeader,
    headers: &ImageHeaders,
    guard: &mut AllocGuard,
    on_rows: &mut impl FnMut(u32, u32, u32, u32, &mut Vec<u8>) -> std::result::Result<(), E>,
) -> Result<std::result::Result<StreamRgb8Outcome, E>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    use crate::modular::palette::PaletteContext;
    use crate::modular::transform::Transform;

    let metadata = &headers.metadata;
    check_supported_modular(header, metadata, FramePurpose::Displayed)?;

    let (specs, num_colour) = initial_channels(header, metadata, geometry)?;
    if num_colour != 3 || specs.len() != 3 {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }
    let group_dim = geometry.group_dim();
    let options = ModularOptions {
        stream_index: 0,
        bits_per_sample: metadata.bit_depth.bits_per_sample(),
        ..ModularOptions::level10()
    };

    // Parse LfGlobal (G.1) without allocating full-frame channel storage.
    let (global_tree, mod_header, prefix_channels, first_undecoded) = {
        let mut reader = BitReader::new(section_slice(codestream, base, toc, 0)?);
        let _lf_dequant = crate::vardct::quantizer::read_lf_channel_dequantization(&mut reader)?;
        let have_global_tree = reader.read_bool()?;
        let global_tree = if have_global_tree {
            Some(read_global_tree(&mut reader, &options, guard)?)
        } else {
            None
        };
        let source = tree_source(global_tree.as_ref(), true);
        let (mod_header, prefix_channels, first_undecoded) =
            crate::modular::decode_global_modular_prefix_only(
                &mut reader,
                &specs,
                &options,
                source,
                group_dim,
                guard,
            )?;
        (global_tree, mod_header, prefix_channels, first_undecoded)
    };

    // Check pass-0 minshift and ensure every undecoded channel is full-resolution
    // (`hshift == 0, vshift == 0`, larger than `group_dim`) and every global
    // transform is unconditionally tile-local.
    let pairs = header.passes.pairs_with_implicit_final();
    let pass0_minshift = pairs
        .iter()
        .find(|&&(_, last_pass)| last_pass == 0)
        .map_or(3i32, |&(downsample, _)| downsample.trailing_zeros() as i32);
    if pass0_minshift != 0 {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }

    let nb_meta = mod_header.layout().nb_meta_channels;
    let all_specs = &mod_header.layout().specs;
    if first_undecoded != nb_meta || all_specs.len() <= nb_meta {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }
    let frame_w = geometry.width();
    let frame_h = geometry.height();
    for spec in all_specs.iter().skip(nb_meta) {
        if spec.hshift != 0
            || spec.vshift != 0
            || spec.width != frame_w
            || spec.height != frame_h
            || (spec.width <= group_dim && spec.height <= group_dim)
        {
            return Ok(Ok(StreamRgb8Outcome::Fallback));
        }
    }
    let tile_local_transforms = mod_header.transforms().iter().all(|tr| match tr {
        Transform::Rct { .. } => true,
        Transform::Palette(p) => p.nb_deltas == 0 && p.d_pred == 0,
        Transform::Squeeze { .. } => false,
    });
    if !tile_local_transforms {
        return Ok(Ok(StreamRgb8Outcome::Fallback));
    }

    let num_lf_groups = geometry.num_lf_groups();
    let num_groups = geometry.num_groups();
    let num_groups_usize = usize::try_from(num_groups)
        .map_err(|_| unsupported("an oversized group grid", "18181-1 G.4"))?;
    let gdim = group_dim as usize;
    let width = frame_w as usize;
    let height = frame_h as usize;
    let groups_x = width.div_ceil(gdim);
    let groups_y = height.div_ceil(gdim);
    let group_ch_count = all_specs.len() - nb_meta;

    let mut sections = Vec::with_capacity(num_groups_usize);
    for group in 0..num_groups {
        let rect = geometry
            .group_rect(group)
            .ok_or_else(|| unsupported("a group index past the grid", "18181-1 G.4"))?;
        let stream_index = stream_index_of::modular_group(geometry, 0, group)?;
        let section = 2 + num_lf_groups + group;
        sections.push(GroupSection {
            rect,
            section: usize::try_from(section).unwrap_or(0),
            stream_index,
        });
    }

    // Two rolling RGB8 band buffers (~6 MB at 4096x256x3).
    let max_band_bytes = gdim
        .min(height)
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| DecodeError::out_of_range("modular rgb8 band size", "G.4", width as u64))?;
    let slot_count = if groups_y > 1 { 2 } else { 1 };
    guard.charge((slot_count as u64).saturating_mul(max_band_bytes as u64))?;
    let band_slots: [Mutex<Vec<u8>>; 2] = [
        Mutex::new(vec![0u8; max_band_bytes]),
        Mutex::new(if slot_count == 2 {
            vec![0u8; max_band_bytes]
        } else {
            Vec::new()
        }),
    ];
    let band_remaining: Vec<AtomicUsize> =
        (0..groups_y).map(|_| AtomicUsize::new(groups_x)).collect();
    let next_emit_gy = AtomicUsize::new(0);
    let next_group = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let total_charged = AtomicU64::new(0);
    let first_error: Mutex<Option<(usize, DecodeError)>> = Mutex::new(None);
    let mut sink_err: Option<E> = None;

    let workers = crate::parallel::worker_count(num_groups_usize, 1).max(1);
    let per_worker_budget = guard.remaining() / u64::try_from(workers + 1).unwrap_or(1).max(1);
    let palette_ctx = PaletteContext {
        bits_per_sample: options.bits_per_sample,
        wp_header: mod_header.wp_header(),
    };
    let transforms = mod_header.transforms();
    let prefix_ref = &prefix_channels;
    let sections_ref = &sections;
    let global_tree_ref = global_tree.as_ref();

    type Rgb8RowCallback<'a, E> =
        &'a mut dyn FnMut(u32, u32, u32, u32, &mut Vec<u8>) -> std::result::Result<(), E>;

    let drain_ready_bands =
        |on_rows_slot: &mut Option<Rgb8RowCallback<'_, E>>,
         sink_err_slot: &mut Option<&mut Option<E>>| {
            while !abort.load(Ordering::Acquire) {
                let gy = next_emit_gy.load(Ordering::Acquire);
                if gy >= groups_y {
                    break;
                }
                if band_remaining
                    .get(gy)
                    .is_none_or(|rem| rem.load(Ordering::Acquire) != 0)
                {
                    break;
                }
                let y0 = gy * gdim;
                let band_h = (height - y0).min(gdim);
                if let Some(slot) = band_slots.get(gy & 1)
                    && let Ok(mut buf) = slot.lock()
                    && let Some(cb) = on_rows_slot.as_deref_mut()
                    && let Err(e) = cb(
                        frame_w,
                        frame_h,
                        u32::try_from(y0).unwrap_or(u32::MAX),
                        u32::try_from(band_h).unwrap_or(u32::MAX),
                        &mut buf,
                    )
                {
                    if let Some(se) = sink_err_slot.as_deref_mut() {
                        *se = Some(e);
                    }
                    abort.store(true, Ordering::Release);
                    break;
                }
                next_emit_gy.store(gy + 1, Ordering::Release);
            }
        };

    let run_worker = |worker_id: usize,
                      mut on_rows_slot: Option<Rgb8RowCallback<'_, E>>,
                      mut sink_err_slot: Option<&mut Option<E>>| {
        let mut tile_rgb: Vec<u8> = Vec::new();
        let mut tile_specs: Vec<ChannelSpec> = Vec::with_capacity(group_ch_count);

        loop {
            if worker_id == 0 {
                drain_ready_bands(&mut on_rows_slot, &mut sink_err_slot);
            }
            if abort.load(Ordering::Acquire) {
                break;
            }
            let group_idx = next_group.fetch_add(1, Ordering::Relaxed);
            if group_idx >= num_groups_usize {
                break;
            }
            let gy = group_idx / groups_x;

            // Keep at most 2 bands in flight so `band_slots[gy & 1]` is never
            // overwritten before `gy - 2` has been emitted.
            while !abort.load(Ordering::Acquire) && gy >= next_emit_gy.load(Ordering::Acquire) + 2 {
                if worker_id == 0 {
                    drain_ready_bands(&mut on_rows_slot, &mut sink_err_slot);
                }
                std::thread::yield_now();
            }
            if abort.load(Ordering::Acquire) {
                break;
            }

            let Some(job) = sections_ref.get(group_idx) else {
                break;
            };
            let tile_w = job.rect.width as usize;
            let tile_h = job.rect.height as usize;
            tile_specs.clear();
            for _ in 0..group_ch_count {
                tile_specs.push(ChannelSpec::new(job.rect.width, job.rect.height));
            }

            let mut budget = AllocGuard::new(&Limits {
                max_alloc_bytes: per_worker_budget,
                ..Limits::relaxed()
            });
            let res = (|| -> Result<()> {
                let mut tile_channels = if let Some(decoded) = decode_group_image(
                    codestream,
                    base,
                    toc,
                    job,
                    &tile_specs,
                    global_tree_ref,
                    &options,
                    &mut budget,
                )? {
                    decoded.into_channels()
                } else {
                    let mut zeros = Vec::with_capacity(tile_specs.len());
                    for &spec in &tile_specs {
                        zeros.push(Channel::new(spec, &mut budget)?);
                    }
                    zeros
                };

                if !transforms.is_empty() {
                    if !prefix_ref.is_empty() {
                        let mut full = Vec::with_capacity(prefix_ref.len() + tile_channels.len());
                        full.extend(prefix_ref.iter().cloned());
                        full.append(&mut tile_channels);
                        tile_channels = full;
                    }
                    for tr in transforms.iter().rev() {
                        crate::modular::transform::apply_inverse(
                            &mut tile_channels,
                            tr,
                            &palette_ctx,
                            &mut budget,
                        )?;
                    }
                }

                let [rc, gc, bc] = tile_channels.as_slice() else {
                    return Err(DecodeError::out_of_range(
                        "decoded channel count",
                        "G.1.3",
                        tile_channels.len() as u64,
                    ));
                };
                let tile_pixels = tile_w * tile_h;
                let tile_bytes = tile_pixels * 3;
                if tile_rgb.len() != tile_bytes {
                    tile_rgb.resize(tile_bytes, 0);
                }
                let rs = rc.samples();
                let gs = gc.samples();
                let bs = bc.samples();
                #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
                for (dst, ((&r, &g), &b)) in
                    tile_rgb.chunks_exact_mut(3).zip(rs.iter().zip(gs).zip(bs))
                {
                    dst.copy_from_slice(&[
                        r.clamp(0, 255) as u8,
                        g.clamp(0, 255) as u8,
                        b.clamp(0, 255) as u8,
                    ]);
                }

                let band_h = (height - gy * gdim).min(gdim);
                let band_bytes = band_h * width * 3;
                let dst_x0_bytes = (job.rect.x0 as usize) * 3;
                let row_bytes = tile_w * 3;
                let band_stride = width * 3;
                {
                    let slot = band_slots
                        .get(gy & 1)
                        .ok_or_else(|| unsupported("invalid modular band slot", "18181-1 G.4"))?;
                    let mut band_buf = slot.lock().map_err(|_| {
                        unsupported("a poisoned modular band buffer", "18181-1 G.4")
                    })?;
                    if band_buf.len() != band_bytes {
                        band_buf.resize(band_bytes, 0);
                    }
                    for r in 0..tile_h {
                        let s = r * row_bytes;
                        let d = r * band_stride + dst_x0_bytes;
                        if let (Some(src), Some(dst)) = (
                            tile_rgb.get(s..s + row_bytes),
                            band_buf.get_mut(d..d + row_bytes),
                        ) {
                            dst.copy_from_slice(src);
                        }
                    }
                }
                Ok(())
            })();

            match res {
                Ok(()) => {
                    total_charged.fetch_add(budget.charged(), Ordering::Relaxed);
                    if let Some(rem) = band_remaining.get(gy) {
                        rem.fetch_sub(1, Ordering::Release);
                    }
                }
                Err(err) => {
                    if let Ok(mut fe) = first_error.lock()
                        && fe.as_ref().is_none_or(|&(idx, _)| group_idx < idx)
                    {
                        *fe = Some((group_idx, err));
                    }
                    abort.store(true, Ordering::Release);
                    break;
                }
            }
        }

        if worker_id == 0 {
            while !abort.load(Ordering::Acquire) && next_emit_gy.load(Ordering::Acquire) < groups_y
            {
                drain_ready_bands(&mut on_rows_slot, &mut sink_err_slot);
                if next_emit_gy.load(Ordering::Acquire) < groups_y && !abort.load(Ordering::Acquire)
                {
                    std::thread::yield_now();
                }
            }
        }
    };

    std::thread::scope(|scope| {
        for wid in 1..workers {
            scope.spawn(move || {
                run_worker(wid, None, None);
            });
        }
        run_worker(0, Some(on_rows), Some(&mut sink_err));
    });

    if let Ok(mut fe) = first_error.lock()
        && let Some((_, err)) = fe.take()
    {
        return Err(err);
    }
    if let Some(err) = sink_err {
        return Ok(Err(err));
    }
    guard.charge(total_charged.load(Ordering::Relaxed))?;

    Ok(Ok(StreamRgb8Outcome::Streamed {
        width: frame_w,
        height: frame_h,
    }))
}

/// H.6 plus G.4.2's last paragraph, over a frame's extra channels.
///
/// The decoded integers are interpreted according to `ec_info[i].bit_depth`:
/// nominal full scale is `(1 << bits_per_sample) - 1`, so a sample becomes
/// `value / max`, the same `[0, 1]` scale the colour channels are on after
/// Annex L and the scale 18181-3 §4.2 grades. The values are **not** clipped —
/// a lossy alpha channel legitimately overshoots, and clipping here would hide
/// it from the conformance metric.
///
/// # K.2 upsampling
///
/// A channel is stored at `ceil(image / (ec_upsampling[i] << dim_shift))`
/// (F.2) and rendered at the frame's upsampled size; L.4 names the factor `f`
/// that closes the gap and K.2 is the filter. It is applied here, on the
/// channel's own `[0, 1]` scale, before anything else sees the plane —
/// K.3.2's patch blending needs the alpha channel at the colour channels'
/// resolution, and Table K.1 requires exactly that when a patch blends.
fn extra_channel_planes(
    partial: crate::modular::PartialModular,
    options: &ModularOptions,
    header: &FrameHeader,
    metadata: &ImageMetadata,
    geometry: &FrameGeometry,
    weights: &UpsamplingWeightSet,
    guard: &mut AllocGuard,
) -> Result<crate::vardct::render::ExtraPlanes> {
    let (out_width, out_height) = (geometry.upsampled_width(), geometry.upsampled_height());
    let num_extra = metadata.num_extra();
    if num_extra == 0 {
        return Ok(crate::vardct::render::ExtraPlanes::empty(
            out_width, out_height,
        ));
    }
    let channels = partial.into_image(options, guard)?.into_channels();
    if channels.len() != num_extra {
        return Err(DecodeError::out_of_range(
            "decoded extra-channel count",
            "G.1.3",
            channels.len() as u64,
        ));
    }
    let mut planes =
        crate::vardct::render::ExtraPlanes::zeros(out_width, out_height, num_extra, guard)?;
    let target = PlaneDims::new(out_width as usize, out_height as usize);
    for (index, channel) in channels.iter().enumerate() {
        let bd = metadata
            .ec_info
            .get(index)
            .map_or(metadata.bit_depth, |info| info.bit_depth);
        // The stored size: the frame grid shifted by this channel's own
        // subsampling.
        let shift = ec_frame_shift(header, metadata, index)?;
        let src_width = shifted_ceil(geometry.width(), shift);
        let src_height = shifted_ceil(geometry.height(), shift);
        let src_dims = PlaneDims::new(src_width as usize, src_height as usize);
        let mut samples = Vec::with_capacity(src_dims.width.saturating_mul(src_dims.height));
        for y in 0..src_height {
            for x in 0..src_width {
                samples.push(decode_modular_sample(channel.get(x, y), bd));
            }
        }
        // L.4's factor `f`, relative to the image rather than to the frame.
        let factor = ec_total_upsampling(header, metadata, index)?;
        let upsampled =
            crate::frame::upsample_plane(&samples, src_dims, factor, target, weights, guard)?;
        for (offset, value) in upsampled.iter().enumerate() {
            let (x, y) = (offset % target.width, offset / target.width);
            planes.set(
                index,
                u32::try_from(x).unwrap_or(u32::MAX),
                u32::try_from(y).unwrap_or(u32::MAX),
                *value,
            );
        }
    }
    Ok(planes)
}

/// The frame's `up{k}_weight` tables: D.3's custom ones when `cw_mask`
/// signalled them, K.2's defaults otherwise.
fn upsampling_weights(metadata: &ImageMetadata) -> UpsamplingWeightSet {
    let w = &metadata.upsampling;
    UpsamplingWeightSet::new(w.up2.clone(), w.up4.clone(), w.up8.clone())
}

/// K.1: upsamples the frame's colour planes by `frame_header.upsampling`.
///
/// Runs after Annex J and before Annex K's features, which is the order clause
/// 4 and K.1 fix between them. A no-op at `upsampling == 1`, which keeps every
/// existing path bit-identical.
fn upsample_colour(
    planes: &mut crate::vardct::render::ColourPlanes,
    geometry: &FrameGeometry,
    weights: &UpsamplingWeightSet,
    guard: &mut AllocGuard,
) -> Result<()> {
    let factor = geometry.upsampling();
    if factor == 1 {
        return Ok(());
    }
    let src = planes.dims();
    let target = PlaneDims::new(
        geometry.upsampled_width() as usize,
        geometry.upsampled_height() as usize,
    );
    for plane in &mut planes.planes {
        *plane = crate::frame::upsample_plane(plane, src, factor, target, weights, guard)?;
    }
    planes.width = geometry.upsampled_width();
    planes.height = geometry.upsampled_height();
    Ok(())
}

/// The `LFFrame[frame_header.lf_level]` slot G.2.2 names, checked against the
/// consuming frame's LF grid.
///
/// The shape check is the whole point of doing this once rather than per LF
/// group: an LF frame whose dimensions do not match `ceil(width / 8) x
/// ceil(height / 8)` would otherwise silently contribute zeros at the edges,
/// which reads as a plausible image rather than as an error.
fn lf_frame_slot<'a>(
    lf_frames: &'a LfFrameSlots,
    lf_level: u32,
    geometry: &FrameGeometry,
) -> Result<&'a LfFrame> {
    let index = usize::try_from(lf_level).unwrap_or(usize::MAX);
    let frame = lf_frames
        .get(index)
        .and_then(Option::as_ref)
        .ok_or_else(|| unsupported("kUseLfFrame with no stored LF frame", "18181-1 G.2.2"))?;
    let expected = (geometry.width().div_ceil(8), geometry.height().div_ceil(8));
    if (frame.width, frame.height) != expected {
        return Err(DecodeError::out_of_range(
            "LF frame dimensions against the frame's LF grid",
            "F.1",
            u64::from(frame.width),
        ));
    }
    Ok(frame)
}

/// I.5.2's adaptive smoothing pass, over the **frame-wide** LF image.
///
/// # Why this is not a per-LF-group operation
///
/// I.5.2 scopes the pass to "each LF sample of the image that is not in the
/// first or last row or column", and closes by having I.8 read "the
/// dequantized LF image". Both name the frame, not the LF group. Running the
/// pass per LF group instead skips the first and last row and column of
/// *every* group, so each internal LF-group seam keeps its unsmoothed values
/// while both sides of it were smoothed — and, worse, the samples one step
/// inside the seam are smoothed against a 3x3 neighbourhood that stops at the
/// group edge instead of continuing into the next group.
///
/// The two readings coincide exactly for any frame with a single LF group,
/// which is every fixture below 2048x2048 — that is why this survived slice 8
/// and its whole flip-point probe. It is visible on `bike` (2048x2560, one
/// internal seam at y = 2048) as a 16-row band carrying the entire remaining
/// error, and on the corpus-free reproducer fixture 64. Evidence and
/// localisation are the concurrent agent's, in
/// `docs/experiments/2026-08-04-negative-transfer-function-branch.md` §6.
///
/// # Why assembling after I.6 is sound
///
/// The clause's order is dequantize, then I.6 chroma-from-luma, then smooth.
/// The first two are per-sample: dequantization uses the group's own
/// `extra_precision` and the frame's `mXDC`/`mYDC`/`mBDC`, and I.6's LF arm
/// uses `x_factor_lf`/`b_factor_lf`, which are frame-wide constants from
/// I.2.3 rather than the per-64x64-tile factors the HF arm uses. Neither
/// looks at a neighbouring sample, so doing them per group and only then
/// assembling gives the same image as assembling first. Smoothing is the one
/// stage with a spatial footprint, and it is the one done frame-wide.
///
/// # Errors
///
/// A limit error if the frame-wide LF image exceeds the allocation budget, or
/// [`DecodeError::FieldOutOfRange`] if the three planes disagree in shape.
/// One LF group's origin in the 1/8 frame image. An LF group rectangle starts
/// at a multiple of `8 * group_dim`, so the division is exact.
fn lf_image_origin(geometry: &FrameGeometry, index: usize) -> Result<(u32, u32)> {
    let rect = geometry
        .lf_group_rect(index as u64)
        .ok_or_else(|| unsupported("an LF group index past the grid", "18181-1 G.2"))?;
    Ok((rect.x0 / 8, rect.y0 / 8))
}

/// Gathers the per-group dequantized LF planes into one frame-wide image at
/// 1/8 resolution: the [X, Y, B] planes I.5.2 smooths, and the image an
/// LF-only decode finishes directly.
fn gather_lf_frame(
    lf_groups: &[LfGroupState],
    geometry: &FrameGeometry,
    guard: &mut AllocGuard,
) -> Result<[crate::vardct::lf::DequantPlane; 3]> {
    use crate::vardct::lf::DequantPlane;

    let width = geometry.width().div_ceil(8);
    let height = geometry.height().div_ceil(8);
    let cells = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| unsupported("an oversized LF image", "18181-1 I.5.2"))?;
    guard.charge(cells as u64 * 4 * 3)?;

    let mut planes = [
        DequantPlane {
            width,
            height,
            samples: vec![0.0; cells],
        },
        DequantPlane {
            width,
            height,
            samples: vec![0.0; cells],
        },
        DequantPlane {
            width,
            height,
            samples: vec![0.0; cells],
        },
    ];
    for (index, state) in lf_groups.iter().enumerate() {
        let (x0, y0) = lf_image_origin(geometry, index)?;
        for (c, source) in [&state.lf.x, &state.lf.y, &state.lf.b]
            .into_iter()
            .enumerate()
        {
            let Some(dest) = planes.get_mut(c) else {
                continue;
            };
            let copy_w = (source.width as usize).min((width as usize).saturating_sub(x0 as usize));
            let copy_h =
                (source.height as usize).min((height as usize).saturating_sub(y0 as usize));
            let sw = source.width as usize;
            let dw = width as usize;
            for y in 0..copy_h {
                let s_off = y * sw;
                let d_off = (y0 as usize + y) * dw + x0 as usize;
                if let (Some(src), Some(dst)) = (
                    source.samples.get(s_off..s_off + copy_w),
                    dest.samples.get_mut(d_off..d_off + copy_w),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    Ok(planes)
}

/// Scatters a smoothed frame-wide LF image back into the per-group planes
/// the HF passes read.
fn scatter_lf_frame(
    lf_groups: &mut [LfGroupState],
    geometry: &FrameGeometry,
    smoothed: &[crate::vardct::lf::DequantPlane; 3],
) -> Result<()> {
    for (index, state) in lf_groups.iter_mut().enumerate() {
        let (x0, y0) = lf_image_origin(geometry, index)?;
        for (c, dest) in [&mut state.lf.x, &mut state.lf.y, &mut state.lf.b]
            .into_iter()
            .enumerate()
        {
            let Some(source) = smoothed.get(c) else {
                continue;
            };
            let copy_w =
                (dest.width as usize).min((source.width as usize).saturating_sub(x0 as usize));
            let copy_h =
                (dest.height as usize).min((source.height as usize).saturating_sub(y0 as usize));
            let sw = source.width as usize;
            let dw = dest.width as usize;
            for y in 0..copy_h {
                let s_off = (y0 as usize + y) * sw + x0 as usize;
                let d_off = y * dw;
                if let (Some(src), Some(dst)) = (
                    source.samples.get(s_off..s_off + copy_w),
                    dest.samples.get_mut(d_off..d_off + copy_w),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    Ok(())
}

fn smooth_lf_image(
    lf_groups: &mut [LfGroupState],
    geometry: &FrameGeometry,
    multipliers: &crate::vardct::quantizer::LfDequantMultipliers,
    guard: &mut AllocGuard,
) -> Result<()> {
    use crate::vardct::lf::adaptive_smoothing;

    let planes = gather_lf_frame(lf_groups, geometry, guard)?;
    let [fx, fy, fb] = &planes;
    let (sx, sy, sb) = adaptive_smoothing(fx, fy, fb, multipliers)?;
    scatter_lf_frame(lf_groups, geometry, &[sx, sy, sb])
}

/// G.2.2's substitution: one LF group's worth of `LFFrame[...]`.
///
/// `rect` is the LF group's *pixel* rectangle, so its origin is a multiple of
/// `8 * group_dim` and dividing by 8 is exact.
fn lf_from_frame(frame: &LfFrame, rect: Rect) -> crate::vardct::lf::DequantizedLf {
    use crate::vardct::lf::{DequantPlane, DequantizedLf};

    let (x0, y0) = (rect.x0 / 8, rect.y0 / 8);
    let width = (rect.x0 + rect.width).div_ceil(8).saturating_sub(x0);
    let height = (rect.y0 + rect.height).div_ceil(8).saturating_sub(y0);
    let cut = |plane: &Vec<f32>| -> DequantPlane {
        let mut samples = Vec::with_capacity(width as usize * height as usize);
        for y in 0..height {
            for x in 0..width {
                let (sx, sy) = (x0 + x, y0 + y);
                let value = if sx < frame.width && sy < frame.height {
                    plane
                        .get(sy as usize * frame.width as usize + sx as usize)
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                samples.push(value);
            }
        }
        DequantPlane {
            width,
            height,
            samples,
        }
    };
    let [x, y, b] = &frame.planes;
    DequantizedLf {
        x: cut(x),
        y: cut(y),
        b: cut(b),
    }
}

/// `Sharpness` at an LF-group-relative 8x8 block, clamped to the plane.
///
/// A varblock never crosses the LF-group edge (G.2.4, enforced by
/// `place_varblocks`), so the only way a lookup lands outside is the partial
/// last block row/column of a frame whose size is not a multiple of 8 — where
/// `Channel::get` returning 0 is the right answer anyway.
/// A Table I.1 sample or block extent as `u32`, saturating rather than
/// wrapping. Every caller passes a value at most 256.
fn small(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// A frame-relative block coordinate as `usize`.
fn wide(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

fn sharpness_at(sharpness: &Channel, bx: u32, by: u32) -> u32 {
    sharpness.get(bx, by).clamp(0, 7).unsigned_abs()
}

/// The `OpsinInverseMatrix` bundle in force, signalled or default (Table L.1).
fn opsin(metadata: &ImageMetadata) -> crate::headers::opsin::OpsinInverseMatrix {
    metadata.opsin_inverse_matrix.unwrap_or_default()
}

/// L.2.2's transform, built from the signalled bundle and `intensity_target`.
fn opsin_inverse(metadata: &ImageMetadata) -> OpsinInverse {
    let oim = opsin(metadata);
    OpsinInverse::new(
        oim.inverse_matrix,
        oim.opsin_bias,
        metadata.tone_mapping.intensity_target,
    )
}

/// Sanitizes `tone_mapping.intensity_target` against non-positive or non-finite
/// values, falling back to the 255-nit nominal default (18181-1 E.3 / L.2.2).
fn sanitized_intensity_target(intensity_target: f32) -> f32 {
    if intensity_target.is_finite() && intensity_target > 0.0 {
        intensity_target
    } else {
        jpxl_core::color::NOMINAL_INTENSITY_TARGET
    }
}

/// Inverse of [`jpxl_core::color::linear_to_rec709`] (ITU-R BT.709-6 EOTF),
/// honoring [`jpxl_core::color::NEGATIVES_TAKE_THE_LINEAR_SEGMENT`] entry 1.
fn rec709_to_linear(v: f32) -> f32 {
    const THRESH: f32 = 4.5 * 0.018;
    if jpxl_core::color::NEGATIVES_TAKE_THE_LINEAR_SEGMENT[1] && v < THRESH {
        return v / 4.5;
    }
    let a = v.abs();
    let decoded = if a < THRESH {
        a / 4.5
    } else {
        ((a + 0.099) / 1.099).powf(1.0 / 0.45)
    };
    if v < 0.0 { -decoded } else { decoded }
}

/// Applies the inverse HLG OOTF + HLG OETF (18181-1 §E.2 NOTE 4, ITU-R BT.2100
/// Table 5) to display-referred linear RGB planes in place (`1.0 =
/// intensity_target` nits -> non-linear HLG signal in `[0, 1]`).
fn apply_hlg_inverse_ootf_and_oetf(
    planes: &mut crate::vardct::render::ColourPlanes,
    intensity_target: f32,
) {
    let gamma = f64::from(jpxl_core::color::hlg_system_gamma(intensity_target));
    let inv_gamma_m1 = (1.0 / gamma) - 1.0;

    let map_band = |r: &mut [f32], g: &mut [f32], b: &mut [f32]| {
        for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
            let (rd, gd, bd) = (*rp, *gp, *bp);
            let yd = 0.2627 * f64::from(rd) + 0.6780 * f64::from(gd) + 0.0593 * f64::from(bd);
            if yd <= 0.0 || yd.is_nan() {
                *rp = 0.0;
                *gp = 0.0;
                *bp = 0.0;
                continue;
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "intentional f64-to-f32 narrowing of positive HLG inverse OOTF scale"
            )]
            let scale = yd.powf(inv_gamma_m1) as f32;
            *rp = jpxl_core::color::hlg_oetf(rd * scale);
            *gp = jpxl_core::color::hlg_oetf(gd * scale);
            *bp = jpxl_core::color::hlg_oetf(bd * scale);
        }
    };

    let first_len = planes.planes.first().map_or(0, Vec::len);
    let workers = crate::parallel::worker_count(
        planes.planes.iter().map(Vec::len).sum(),
        crate::parallel::MIN_MAP_SAMPLES_PER_WORKER,
    );
    if !planes.planes.iter().all(|p| p.len() == first_len) {
        let [r, g, b] = &mut planes.planes;
        map_band(r, g, b);
        return;
    }
    let sample_bands = crate::parallel::bands(first_len, workers);
    let band_len = sample_bands.first().map_or(0, |band| band.len());
    if sample_bands.len() <= 1 || band_len == 0 {
        let [r, g, b] = &mut planes.planes;
        map_band(r, g, b);
        return;
    }
    std::thread::scope(|scope| {
        let [c0, c1, c2] = planes.planes.each_mut().map(|p| p.chunks_mut(band_len));
        for ((b0, b1), b2) in c0.zip(c1).zip(c2) {
            scope.spawn(move || map_band(b0, b1, b2));
        }
    });
}

/// Applies the signalled primaries conversion and transfer function to L.2.2's
/// linear-light sRGB (D65) output.
///
/// # Which colour space the output is in
///
/// L.2.2 produces **linear** light in sRGB primaries with D65 white point (`1.0
/// = intensity_target` nits). 18181-3 §4.2 compares samples "in the colour
/// space specified by the reference ICC profile", and for the conformance
/// corpus that profile is exactly the codestream's own signalled encoding:
/// `bike_5` signals `k709` and ships a BT.709 `reference.icc`, `opsin_inverse`
/// signals `kSRGB` and ships an sRGB one. So the decoder's output space is the
/// signalled encoding, and this function is the step that gets there.
///
/// The exception is `want_icc`. Clause 4's note is explicit: when
/// `xyb_encoded` is set, `colour_encoding`, `bit_depth` and any embedded ICC
/// profile are **suggestions** about what to do after the conversion to linear
/// sRGB — so with `want_icc` there is no signalled enumerated encoding to
/// convert to, and the output stays linear.
fn apply_transfer_function(
    planes: &mut crate::vardct::render::ColourPlanes,
    metadata: &ImageMetadata,
) -> Result<()> {
    use crate::headers::colour::CustomTransferFunction;
    use crate::headers::enums::{Primaries, TransferFunction, WhitePoint};

    let ce = &metadata.colour_encoding;
    if ce.want_icc {
        return Ok(());
    }
    if ce.white_point != WhitePoint::KD65 {
        return Err(unsupported("a non-D65 white point", "18181-1 L.2.2"));
    }
    // L.2.2 hands back linear sRGB (D65). Convert to BT.2100 or Display P3
    // primaries when signalled.
    if !ce.is_grey() {
        match ce.primaries {
            Primaries::KSrgb => {}
            Primaries::K2100 => {
                crate::vardct::render::apply_3x3_matrix_colour_planes(
                    planes,
                    &jpxl_core::color::SRGB_TO_BT2020,
                );
            }
            Primaries::KP3 => {
                crate::vardct::render::apply_3x3_matrix_colour_planes(
                    planes,
                    &jpxl_core::color::SRGB_TO_P3,
                );
            }
            _ => {
                return Err(unsupported(
                    "primaries other than sRGB, BT.2100 or P3",
                    "18181-1 L.2.2",
                ));
            }
        }
    }

    match ce.tf {
        CustomTransferFunction::Enumerated(TransferFunction::KSrgb) => {
            crate::vardct::render::map_plane_slices(planes, jpxl_core::color::linear_to_srgb_slice);
            Ok(())
        }
        CustomTransferFunction::Enumerated(TransferFunction::K709) => {
            crate::vardct::render::map_plane_slices(
                planes,
                jpxl_core::color::linear_to_rec709_slice,
            );
            Ok(())
        }
        CustomTransferFunction::Enumerated(TransferFunction::KLinear) => Ok(()),
        CustomTransferFunction::Enumerated(TransferFunction::KPq) => {
            let target = sanitized_intensity_target(metadata.tone_mapping.intensity_target);
            let scale = target / jpxl_core::color::PQ_MAX_NITS;
            crate::vardct::render::map_planes(planes, move |v| {
                jpxl_core::color::pq_oetf(v * scale)
            });
            Ok(())
        }
        CustomTransferFunction::Enumerated(TransferFunction::KHlg) => {
            let target = sanitized_intensity_target(metadata.tone_mapping.intensity_target);
            apply_hlg_inverse_ootf_and_oetf(planes, target);
            Ok(())
        }
        CustomTransferFunction::Gamma(gamma) => {
            // E.7: gamma is the OETF exponent scaled by 10^7.
            let exponent = f64::from(gamma) / 1e7;
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a deliberate one-time narrowing of a bounded exponent"
            )]
            let exponent = exponent as f32;
            crate::vardct::render::map_planes(planes, |v| {
                jpxl_core::color::linear_to_gamma(v, exponent)
            });
            Ok(())
        }
        _ => Err(unsupported(
            "a transfer function other than sRGB, BT.709, linear, PQ, HLG or gamma",
            "18181-1 E.6",
        )),
    }
}

/// Quantizes one sample to an integer on the `[0, max]` scale.
///
/// Scale, round, clamp, cast; non-finite samples become 0 rather than
/// trapping the cast.
fn quantize_sample(v: f32, max: f32) -> i32 {
    let scaled = (v * max).round();
    if scaled.is_finite() {
        // Clamped into [0, max] with max < 2^32 before the cast,
        // so the narrowing is exact for every reachable value.
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the value is clamped to [0, max] first"
        )]
        let quantized = scaled.clamp(0.0, max) as i32;
        quantized
    } else {
        0
    }
}

/// Quantizes one plane's samples to integers on the `[0, max]` scale.
///
/// Serial core of [`quantize_plane_banded`].
fn quantize_samples(samples: &[f32], max: f32) -> Vec<i32> {
    samples.iter().map(|v| quantize_sample(*v, max)).collect()
}

/// [`quantize_samples`] on the 8-bit fast path.
fn quantize_samples_8bit(samples: &[f32]) -> Vec<i32> {
    let mut out = vec![0; samples.len()];
    quantize_band_into(samples, &mut out, 255.0);
    out
}

/// Quantizes one band in place, choosing the 8-bit fast path when it applies.
///
/// The 8-bit path is AVX2 where the host supports it and the scalar reference
/// everywhere else; both are exact (see [`quantize_8bit_avx2`]). Any other
/// scale keeps the original scalar loop untouched.
fn quantize_band_into(input: &[f32], output: &mut [i32], max: f32) {
    if max == 255.0 {
        #[cfg(target_arch = "x86_64")]
        if jpxl_core::cpu::has_avx2() {
            // SAFETY: `has_avx2` has just confirmed AVX2 on this host, which
            // is the whole contract of `quantize_8bit_avx2`.
            #[allow(unsafe_code)]
            unsafe {
                quantize_8bit_avx2(input, output);
            }
            return;
        }
    }
    for (v, slot) in input.iter().zip(output.iter_mut()) {
        *slot = quantize_sample(*v, max);
    }
}

/// Width of one AVX2 lane group.
#[cfg(target_arch = "x86_64")]
const AVX2_LANES: usize = 8;

/// AVX2 kernel for the 8-bit quantization, exact against [`quantize_sample`].
///
/// Per lane: `s = v * 255.0`; drop lanes where the ordered compares
/// `s >= 0.0 && s <= f32::MAX` fail (NaN and both infinities); clamp to 255;
/// truncate; convert back and bump when the residual is `>= 0.5`. That is
/// `round`'s ties-away-from-zero rule for non-negative values without ever
/// forming `s + 0.5`, which would round the predecessor of a half-integer up.
/// The leftover `len % 8` lanes go through the scalar reference.
///
/// Calling it is `unsafe` unless the host supports AVX2 (see
/// [`jpxl_core::cpu::has_avx2`]); that is the whole contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn quantize_8bit_avx2(input: &[f32], output: &mut [i32]) {
    use core::arch::x86_64::{
        _CMP_GE_OQ, _CMP_LE_OQ, _mm256_and_ps, _mm256_and_si256, _mm256_castps_si256,
        _mm256_cmp_ps, _mm256_cvtepi32_ps, _mm256_cvttps_epi32, _mm256_loadu_ps, _mm256_min_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_sub_ps,
    };

    let scale = _mm256_set1_ps(255.0);
    let max = _mm256_set1_ps(255.0);
    let zero = _mm256_set1_ps(0.0);
    let largest = _mm256_set1_ps(f32::MAX);
    let half = _mm256_set1_ps(0.5);

    let mut done = 0usize;
    for (src, dst) in input
        .chunks_exact(AVX2_LANES)
        .zip(output.chunks_exact_mut(AVX2_LANES))
    {
        done += AVX2_LANES;
        // SAFETY: `src` is exactly one 8-lane chunk, and an unaligned load
        // imposes no further alignment requirement.
        #[allow(unsafe_code, reason = "exact 8-lane chunk, unaligned load")]
        let quantized = unsafe {
            let scaled = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr()), scale);
            let in_range = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(scaled, zero),
                _mm256_cmp_ps::<_CMP_LE_OQ>(scaled, largest),
            );
            let clamped = _mm256_min_ps(scaled, max);
            let truncated = _mm256_cvttps_epi32(clamped);
            let residual = _mm256_sub_ps(clamped, _mm256_cvtepi32_ps(truncated));
            let bump = _mm256_cmp_ps::<_CMP_GE_OQ>(residual, half);
            let rounded = _mm256_sub_epi32(truncated, _mm256_castps_si256(bump));
            _mm256_and_si256(rounded, _mm256_castps_si256(in_range))
        };
        // SAFETY: `dst` is exactly one 8-lane chunk, and an unaligned store
        // imposes no further alignment requirement.
        #[allow(unsafe_code, reason = "exact 8-lane chunk, unaligned store")]
        unsafe {
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), quantized);
        }
    }
    if let (Some(rest_in), Some(rest_out)) = (input.get(done..), output.get_mut(done..)) {
        for (v, slot) in rest_in.iter().zip(rest_out.iter_mut()) {
            *slot = quantize_sample(*v, 255.0);
        }
    }
}

/// [`quantize_samples`] banded over worker threads, written in place.
///
/// Each sample quantizes independently, so the banded run matches the
/// serial result bit for bit.
fn quantize_plane_banded(samples: &[f32], max: f32) -> Vec<i32> {
    quantize_plane_with_workers(
        samples,
        max,
        crate::parallel::worker_count(samples.len(), crate::parallel::MIN_MAP_SAMPLES_PER_WORKER),
    )
}

/// [`quantize_plane_banded`] with an explicit worker count.
///
/// `1` runs the serial loop inline; anything larger bands the samples. The
/// parameter exists so tests can prove worker-count independence; callers
/// want [`quantize_plane_banded`].
fn quantize_plane_with_workers(samples: &[f32], max: f32, workers: usize) -> Vec<i32> {
    let sample_bands = crate::parallel::bands(samples.len(), workers);
    let band_len = sample_bands.first().map_or(0, |band| band.len());
    if sample_bands.len() <= 1 || band_len == 0 {
        return if max == 255.0 {
            quantize_samples_8bit(samples)
        } else {
            quantize_samples(samples, max)
        };
    }
    // One output allocation, banded like the input: workers write their
    // bands in place, so there is no per-band allocation and no concat copy.
    let mut out = vec![0; samples.len()];
    std::thread::scope(|scope| {
        let mut out_bands = out.chunks_mut(band_len);
        debug_assert_eq!(
            out_bands.len(),
            sample_bands.len(),
            "bands tile the samples exactly (see parallel::bands_match_chunks_mut)"
        );
        for (input, output) in samples.chunks(band_len).zip(&mut out_bands) {
            scope.spawn(move || {
                quantize_band_into(input, output, max);
            });
        }
    });
    out
}

/// Turns the frame's float colour planes into a [`DecodedImage`].
///
/// The float planes are kept verbatim (18181-3 §4.2 grades unclipped `f32`);
/// the integer planes are their quantization to `bits_per_sample`, which is
/// what the PGM/PPM writer consumes.
fn assemble_float(
    planes: crate::vardct::render::ColourPlanes,
    extra: crate::vardct::render::ExtraPlanes,
    metadata: &ImageMetadata,
    geometry: &FrameGeometry,
) -> Result<DecodedImage> {
    assemble_float_at(
        planes,
        extra,
        metadata,
        geometry.upsampled_width(),
        geometry.upsampled_height(),
    )
}

/// Quantizes finished float planes into a [`DecodedImage`] at an explicit
/// output size: the frame's upsampled size for a full decode, the 1/8 LF
/// grid for an LF-only one. Both paths share the quantization, the G.1.3
/// channel order, and the unclipped float planes.
fn assemble_float_at(
    planes: crate::vardct::render::ColourPlanes,
    extra: crate::vardct::render::ExtraPlanes,
    metadata: &ImageMetadata,
    width: u32,
    height: u32,
) -> Result<DecodedImage> {
    let num_colour = if metadata.colour_encoding.is_grey() {
        1
    } else {
        3
    };
    let bits = metadata.bit_depth.bits_per_sample();
    let full_scale = |bits: u32| -> f32 {
        if bits >= 32 {
            f32::from(u16::MAX)
        } else {
            ((1u32 << bits) - 1) as f32
        }
    };
    let max = full_scale(bits);

    // Colour and extra planes reach this point at the output size by two
    // different routes (a full decode: `upsample_colour` after Annex J for
    // colour, `extra_channel_planes` at its own L.4 factor for the rest; an
    // LF decode: the 1/8 grid for both). Agreeing here is a conclusion, not
    // an invariant of the types — and every plane below is sized from
    // `width`/`height` alone. Check it rather than truncate silently.
    let expected = (width, height);
    if (planes.width, planes.height) != expected || (extra.width, extra.height) != expected {
        return Err(DecodeError::out_of_range(
            "plane size against the output size",
            "K.2",
            u64::from(extra.width),
        ));
    }
    let total = num_colour + extra.len();
    let mut float_planes = Vec::with_capacity(total);
    let mut integer_planes = Vec::with_capacity(total);
    for samples in planes.planes.into_iter().take(num_colour) {
        integer_planes.push(Plane {
            width,
            height,
            bits_per_sample: bits,
            samples: quantize_plane_banded(&samples, max),
        });
        float_planes.push(FloatPlane {
            width,
            height,
            samples,
        });
    }
    // G.1.3's channel order: the extra channels follow the colour ones, in
    // ascending index order, each on its own `ec_info[i].bit_depth` scale.
    for (index, samples) in extra.planes.into_iter().enumerate() {
        let ec_bits = metadata
            .ec_info
            .get(index)
            .map_or(8, |info| info.bit_depth.bits_per_sample());
        integer_planes.push(Plane {
            width,
            height,
            bits_per_sample: ec_bits,
            samples: quantize_plane_banded(&samples, full_scale(ec_bits)),
        });
        float_planes.push(FloatPlane {
            width,
            height,
            samples,
        });
    }

    Ok(DecodedImage {
        // The caller's output size: the frame's upsampled size for a full
        // decode (K.2 has already run on both the colour and the extra
        // planes), the 1/8 LF grid for an LF-only one.
        width,
        height,
        planes: integer_planes,
        num_colour_channels: num_colour,
        icc_profile: None,
        float_planes: Some(float_planes),
        colour_encoding: metadata.colour_encoding,
        tone_mapping: metadata.tone_mapping,
    })
}

pub(crate) const fn unsupported(feature: &'static str, clause: &'static str) -> DecodeError {
    DecodeError::Unsupported { feature, clause }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    #[test]
    fn shifted_ceil_rounds_up() {
        assert_eq!(shifted_ceil(300, 1), 150);
        assert_eq!(shifted_ceil(301, 1), 151);
        assert_eq!(shifted_ceil(8, 3), 1);
        assert_eq!(shifted_ceil(9, 3), 2);
        assert_eq!(shifted_ceil(5, 0), 5);
    }

    #[test]
    fn plane_max_value_saturates_at_thirty_two_bits() {
        let p = Plane {
            width: 1,
            height: 1,
            bits_per_sample: 8,
            samples: vec![0],
        };
        assert_eq!(p.max_value(), 255);
        let p = Plane {
            bits_per_sample: 32,
            ..p
        };
        assert_eq!(p.max_value(), u32::MAX);
    }

    #[test]
    fn quantize_8bit_fast_path_matches_the_scalar_reference() {
        // Every f32 neighbour of each scaled half-integer threshold, plus the
        // pathological inputs and ragged sizes: the 8-bit slice path must
        // agree with `quantize_sample` sample for sample.
        let next_up = |x: f32| {
            if x.is_nan() || x == f32::INFINITY {
                return x;
            }
            if x == 0.0 {
                return f32::from_bits(1);
            }
            let bits = x.to_bits();
            if x > 0.0 {
                f32::from_bits(bits + 1)
            } else {
                f32::from_bits(bits - 1)
            }
        };
        let next_down = |x: f32| -next_up(-x);
        let mut samples: Vec<f32> = Vec::new();
        for k in 0..=255u32 {
            let threshold = k as f32 + 0.5;
            let v = threshold / 255.0;
            samples.extend([next_down(v), v, next_up(v)]);
            // The scaled product itself, exactly at and around the threshold.
            samples.extend([next_down(threshold), threshold, next_up(threshold)]);
        }
        samples.extend([
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::EPSILON,
            -f32::EPSILON,
            1.0,
            -1.0,
            255.0 / 255.0,
        ]);
        // Odd sizes so bands are ragged.
        for extra in 0..7 {
            samples.push(0.25 * extra as f32);
        }
        let serial = quantize_samples(&samples, 255.0);
        let fast = quantize_samples_8bit(&samples);
        assert_eq!(fast, serial);
        #[cfg(target_arch = "x86_64")]
        if jpxl_core::cpu::has_avx2() {
            let mut avx2 = vec![0; samples.len()];
            // SAFETY: `has_avx2` has just confirmed AVX2 on this host.
            #[allow(unsafe_code)]
            unsafe {
                quantize_8bit_avx2(&samples, &mut avx2);
            }
            assert_eq!(avx2, serial);
        }
        // A non-8-bit scale keeps the plain scalar path.
        assert_eq!(
            quantize_plane_with_workers(&samples, 1000.0, 4),
            quantize_samples(&samples, 1000.0)
        );
        for workers in [0, 1, 2, 3, 8, 64] {
            assert_eq!(
                quantize_plane_with_workers(&samples, 255.0, workers),
                serial,
                "workers {workers}"
            );
        }
        // Sample-by-sample detail on failure.
        for (i, (&v, (&want, &got))) in samples
            .iter()
            .zip(serial.iter().zip(fast.iter()))
            .enumerate()
        {
            assert_eq!(got, want, "sample {i} = {v:e} ({:#010x})", v.to_bits());
        }
    }

    #[test]
    fn quantize_worker_count_never_changes_a_sample() {
        // Threading partitions samples; it must not move a single bit. A
        // ragged fill of over-clamped, negative and non-finite samples
        // exercises every branch of the mapping against the serial run.
        let samples: Vec<f32> = (0..10_000)
            .map(|i| match i % 7 {
                0 => -1.0,
                1 => 2.0,
                2 => f32::NAN,
                3 => f32::INFINITY,
                4 => f32::NEG_INFINITY,
                _ => f32::from(u16::try_from(i % 1000).unwrap_or(0)) / 1000.0,
            })
            .collect();
        let serial = quantize_plane_with_workers(&samples, 255.0, 1);
        for workers in [2, 3, 8, 64] {
            let threaded = quantize_plane_with_workers(&samples, 255.0, workers);
            assert_eq!(threaded, serial, "workers {workers}");
        }
    }

    #[test]
    fn interleaving_clamps_out_of_range_samples() {
        let image = DecodedImage {
            width: 2,
            height: 1,
            num_colour_channels: 1,
            planes: vec![Plane {
                width: 2,
                height: 1,
                bits_per_sample: 8,
                samples: vec![-5, 999],
            }],
            icc_profile: None,
            float_planes: None,
            colour_encoding: crate::headers::colour::ColourEncoding::default(),
            tone_mapping: crate::headers::colour::ToneMapping::default(),
        };
        assert_eq!(image.interleaved_colour(), vec![0u16, 255]);
    }

    // -----------------------------------------------------------------
    // F.2's crop rectangle
    // -----------------------------------------------------------------

    /// A frame that starts at the origin and matches the canvas is the whole
    /// canvas, and reports itself as such so the copy of the running image is
    /// skipped.
    #[test]
    fn an_uncropped_frame_is_the_whole_canvas() {
        let rect = CropRect::intersect(0, 0, 64, 48, 64, 48);
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (0, 0, 64, 48));
        assert!(rect.covers(64, 48));
        assert_eq!(rect.frame_coord(63, 47), (63, 47));
    }

    /// A rectangle strictly inside the canvas: the offset is what turns a
    /// canvas coordinate back into a frame one.
    #[test]
    fn an_inner_rectangle_offsets_both_axes() {
        // `spot`'s layer: 381x145 at (89, 114) on a 600x400 canvas.
        let rect = CropRect::intersect(89, 114, 381, 145, 600, 400);
        assert_eq!(
            (rect.x, rect.y, rect.width, rect.height),
            (89, 114, 381, 145)
        );
        assert!(!rect.covers(600, 400));
        assert_eq!(rect.frame_coord(89, 114), (0, 0));
        assert_eq!(rect.frame_coord(469, 258), (380, 144));
    }

    /// Negative origins clip at the near edges, and — the part a sign error
    /// gets wrong — the frame coordinate at the clipped edge is the *inset*
    /// one, not zero.
    #[test]
    fn negative_origins_clip_and_still_offset() {
        // `sunset_logo`: 2048x1024 at (-662, -100) on a 1386x924 canvas.
        let rect = CropRect::intersect(-662, -100, 2048, 1024, 1386, 924);
        assert_eq!(
            (rect.x, rect.y, rect.width, rect.height),
            (0, 0, 1386, 924),
            "the visible part starts at the canvas origin"
        );
        assert!(
            rect.covers(1386, 924),
            "the far edges land exactly on the canvas's, so it is a full frame"
        );
        assert_eq!(
            rect.frame_coord(0, 0),
            (662, 100),
            "canvas (0,0) is frame (662,100) — reading frame (0,0) here is \
             the classic clamp-the-rectangle-but-not-the-source bug"
        );
        assert_eq!(rect.frame_coord(1385, 923), (2047, 1023));
    }

    /// Overhang past the far edges is dropped, per F.2's "only the
    /// intersection ... is updated".
    #[test]
    fn overhang_past_the_far_edges_is_dropped() {
        let rect = CropRect::intersect(30, 40, 100, 100, 64, 64);
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (30, 40, 34, 24));
        assert!(!rect.covers(64, 64));
        assert_eq!(rect.frame_coord(63, 63), (33, 23));
    }

    /// A rectangle entirely off the canvas contributes nothing, and the empty
    /// ranges make the compositing loops run zero times.
    #[test]
    fn a_rectangle_entirely_off_the_canvas_is_empty() {
        for (x0, y0) in [(-200i64, 0i64), (0, -200), (200, 0), (0, 200)] {
            let rect = CropRect::intersect(x0, y0, 100, 100, 64, 64);
            assert_eq!(rect.width * rect.height, 0, "at ({x0}, {y0})");
            assert_eq!(rect.x_range().count() * rect.y_range().count(), 0);
        }
    }

    /// The extreme `UnpackSigned` values do not overflow the intersection.
    #[test]
    fn extreme_offsets_do_not_overflow() {
        for x0 in [i64::from(i32::MIN), i64::from(i32::MAX)] {
            let rect = CropRect::intersect(x0, 0, u32::MAX, 8, 64, 64);
            assert!(rect.x <= 64 && rect.width <= 64);
        }
    }

    // -----------------------------------------------------------------
    // D.3.2's orientation
    // -----------------------------------------------------------------

    /// Turning a plane twice by a row and its inverse is the identity.
    ///
    /// The eight rows of Table D.4 form a group; four are involutions and the
    /// two rotations are each other's inverse. Composing every row with its
    /// inverse and requiring the identity catches an axis swapped in one
    /// direction only, which is the shape of error a hand-written table makes.
    #[test]
    fn every_orientation_composed_with_its_inverse_is_the_identity() {
        const PAIRS: [(Orientation, Orientation); 8] = [
            (Orientation::Identity, Orientation::Identity),
            (Orientation::FlipHorizontal, Orientation::FlipHorizontal),
            (Orientation::Rotate180, Orientation::Rotate180),
            (Orientation::FlipVertical, Orientation::FlipVertical),
            (Orientation::Transpose, Orientation::Transpose),
            (Orientation::Rotate90Cw, Orientation::Rotate90Ccw),
            (Orientation::AntiTranspose, Orientation::AntiTranspose),
            (Orientation::Rotate90Ccw, Orientation::Rotate90Cw),
        ];
        let (w, h) = (7u32, 5u32);
        for (forward, back) in PAIRS {
            let (mw, mh) = forward.displayed_size(w, h);
            for y in 0..h {
                for x in 0..w {
                    // Where (x, y) lands under `forward`, found by inverting.
                    let mut landed = None;
                    for my in 0..mh {
                        for mx in 0..mw {
                            if forward.source_of(mx, my, w, h) == (x, y) {
                                landed = Some((mx, my));
                            }
                        }
                    }
                    let (mx, my) = landed.expect("every sample has a home");
                    assert_eq!(
                        back.source_of(x, y, mw, mh),
                        (mx, my),
                        "{forward:?} then {back:?} moved ({x}, {y})"
                    );
                }
            }
        }
    }

    /// Each row moves the stored top-left corner to the corner Table D.4's
    /// "first row"/"first column" pair names.
    ///
    /// Read the other way round: `source_of(0, 0, ..)` is the stored sample
    /// that ends up at the displayed origin. For a stored grid whose corners
    /// are (0,0), (W-1,0), (0,H-1) and (W-1,H-1), this is the whole table.
    #[test]
    fn the_displayed_origin_comes_from_the_corner_table_d4_names() {
        let (w, h) = (7u32, 5u32);
        let cases = [
            (Orientation::Identity, (0, 0)),
            (Orientation::FlipHorizontal, (w - 1, 0)),
            (Orientation::Rotate180, (w - 1, h - 1)),
            (Orientation::FlipVertical, (0, h - 1)),
            (Orientation::Transpose, (0, 0)),
            (Orientation::Rotate90Cw, (0, h - 1)),
            (Orientation::AntiTranspose, (w - 1, h - 1)),
            (Orientation::Rotate90Ccw, (w - 1, 0)),
        ];
        for (orientation, want) in cases {
            assert_eq!(
                orientation.source_of(0, 0, w, h),
                want,
                "{orientation:?}'s displayed origin"
            );
        }
    }

    /// Only the four transposing rows swap the reported dimensions.
    #[test]
    fn only_the_transposing_rows_swap_the_dimensions() {
        for value in 1..=8u32 {
            let orientation = Orientation::from_value(value).expect("Table D.4");
            let (w, h) = orientation.displayed_size(7, 5);
            if orientation.swaps_axes() {
                assert_eq!((w, h), (5, 7), "orientation {value}");
            } else {
                assert_eq!((w, h), (7, 5), "orientation {value}");
            }
        }
    }

    /// `apply_orientation` turns every plane, integer and float alike, and is
    /// a permutation: no sample is invented and none is lost.
    #[test]
    fn apply_orientation_turns_integer_and_float_planes_together() {
        let (w, h) = (4u32, 3u32);
        let ints: Vec<i32> = (0..(w * h) as i32).collect();
        let floats: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
        let image = DecodedImage {
            width: w,
            height: h,
            num_colour_channels: 1,
            planes: vec![Plane {
                width: w,
                height: h,
                bits_per_sample: 8,
                samples: ints.clone(),
            }],
            icc_profile: None,
            float_planes: Some(vec![FloatPlane {
                width: w,
                height: h,
                samples: floats,
            }]),
            colour_encoding: crate::headers::colour::ColourEncoding::default(),
            tone_mapping: crate::headers::colour::ToneMapping::default(),
        };
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let turned = apply_orientation(image, Orientation::Rotate90Cw, &mut guard).expect("turn");

        assert_eq!((turned.width, turned.height), (3, 4));
        let plane = turned.planes.first().expect("one plane");
        assert_eq!((plane.width, plane.height), (3, 4));
        let mut sorted = plane.samples.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, ints, "a turn is a permutation, not a resample");
        // Rotating clockwise puts the stored bottom-left sample at the
        // displayed origin: row h-1, column 0, which is sample (h-1)*w = 8.
        assert_eq!(plane.samples.first().copied(), Some(8));

        let floats = turned
            .float_planes
            .as_ref()
            .and_then(|planes| planes.first())
            .expect("one float plane");
        assert_eq!((floats.width, floats.height), (3, 4));
        assert_eq!(floats.samples.first().copied(), Some(8.0));
    }

    /// The identity row is a no-op that does not even reallocate the planes.
    #[test]
    fn the_identity_orientation_returns_the_image_unchanged() {
        let image = DecodedImage {
            width: 2,
            height: 1,
            num_colour_channels: 1,
            planes: vec![Plane {
                width: 2,
                height: 1,
                bits_per_sample: 8,
                samples: vec![3, 7],
            }],
            icc_profile: None,
            float_planes: None,
            colour_encoding: crate::headers::colour::ColourEncoding::default(),
            tone_mapping: crate::headers::colour::ToneMapping::default(),
        };
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let same =
            apply_orientation(image.clone(), Orientation::Identity, &mut guard).expect("no-op");
        assert_eq!(same, image);
    }

    #[test]
    fn garbage_input_is_an_error_not_a_panic() {
        let mut seed = 0x1234_5678u32;
        for _ in 0..500 {
            let mut bytes = vec![0xFFu8, 0x0A];
            for _ in 0..32 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bytes.push((seed >> 15) as u8);
            }
            let _ = decode(&bytes, &Limits::default());
        }
    }

    /// Builds a single-section Modular frame body (G.1 + H.2/H.4.2) whose
    /// 1-leaf global MA tree sets every sample of an 8x8 RGB frame to `value`
    /// (`value` in `1..=16_000`) using prefix codes.
    fn constant_modular_section(value: u32) -> Vec<u8> {
        use crate::testsupport::BitWriter;

        let packed = value * 2; // UnpackSigned(2 * v) == v
        let n = 31 - packed.leading_zeros();
        let rem = packed - (1u32 << n);
        let alphabet_bits = 32 - packed.leading_zeros();

        let mut w = BitWriter::new();
        // G.1.2 LfChannelDequantization: all_default = true.
        w.bool(true);
        // G.1.3 GlobalModular: have_global_tree = true.
        w.bool(true);
        // H.4.2 MA tree: 6 pre-clustered distributions (C.1).
        w.bool(false); // lz77.enabled = false
        w.bool(true).u(2, 1); // simple clustering, nbits = 1
        // Contexts 0..6: only ctx 3 (leaf offset) uses cluster 1.
        for cluster in [0u32, 0, 0, 1, 0, 0] {
            w.u(1, cluster);
        }
        w.bool(true); // use_prefix_code = true (log_alphabet_size = 15)
        w.u(4, 0); // configs[0]: split_exponent = 0
        w.u(4, 15); // configs[1]: split_exponent = 15 (token returned verbatim)
        w.bool(false); // count[0] = 1 (always emits 0)
        w.bool(true).u(4, n).u(n, rem); // count[1] = packed + 1
        // Simple prefix code for cluster 1 with 1 symbol == packed (RFC 7932 §3.4).
        w.u(2, 1).u(2, 0).u(alphabet_bits, packed);
        // Leaf distributions (1 context, always emits 0 residual).
        w.bool(false); // lz77.enabled = false
        w.bool(true); // use_prefix_code = true
        w.u(4, 0); // configs[0]: split_exponent = 0
        w.bool(false); // count[0] = 1
        // H.2 ModularHeader: use_global_tree = true, default_wp = true, nb_transforms = 0.
        w.bool(true).bool(true).u32_field(0, 0, 0);
        w.pad_to_byte();
        w.finish()
    }

    /// Builds a clean-room 2-frame 8x8 8-bit Modular RGB codestream with **no**
    /// extra channels: frame 0 is `kReplace` (`frame0_val`, saved to ref 1),
    /// frame 1 is `kMul` (`frame1_val`, `clamp`, `source = 1`, `is_last = true`).
    fn two_frame_modular_kmul_no_extra(frame0_val: u32, frame1_val: u32, clamp: bool) -> Vec<u8> {
        use crate::testsupport::BitWriter;

        let mut w = BitWriter::new();
        // D.1 signature FF 0A.
        w.u(8, 0xFF).u(8, 0x0A);
        // D.2 SizeHeader: div8 = true, h_div8 = 1 (8px), ratio = 1 (square 8x8).
        w.bool(true).u(5, 0).u(3, 1);
        // D.3 ImageMetadata: all_default=false, extra_fields=false,
        // BitDepth(int, 8), modular_16bit_buffers=false, num_extra=0,
        // xyb_encoded=false, ColourEncoding(all_default=true),
        // extensions=0, default_m=true.
        w.bool(false)
            .bool(false)
            .bool(false)
            .u32_field(0, 0, 0)
            .bool(false)
            .u32_field(0, 0, 0)
            .bool(false)
            .bool(true)
            .u64_field(0)
            .bool(true);
        w.pad_to_byte();

        let write_frame =
            |w: &mut BitWriter, is_mul: bool, clamp: bool, is_last: bool, section: &[u8]| {
                w.bool(false); // all_default
                w.u(2, 0); // frame_type = kRegularFrame
                w.u(1, 1); // encoding = kModular
                w.u64_field(0); // flags = 0
                w.bool(false); // do_YCbCr = false
                w.u32_field(0, 0, 0); // upsampling = 1
                w.u(2, 1); // group_size_shift = 1 (256)
                w.u32_field(0, 0, 0); // passes.num_passes = 1
                w.bool(false); // have_crop = false
                if is_mul {
                    // BlendingInfo: mode = kMul (4 => selector 3, u(2)=1), clamp, source = 1.
                    w.u32_field(3, 2, 1).bool(clamp).u(2, 1);
                } else {
                    // BlendingInfo: mode = kReplace (resets_canvas = true => no source).
                    w.u32_field(0, 0, 0);
                }
                w.bool(is_last); // is_last
                if !is_last {
                    w.u(2, 1); // save_as_reference = 1
                    if !is_mul {
                        w.bool(false); // save_before_ct = false (resets_canvas && can_reference)
                    }
                }
                w.u32_field(0, 0, 0); // name_len = 0
                // RestorationFilter: all_default=false, gab=false, epf_iters=0, ext=0.
                w.bool(false).bool(false).u(2, 0).u64_field(0);
                w.u64_field(0); // frame extensions = 0
                // TOC (F.3): permuted_toc=false, pad, single section size < 1024, pad.
                w.bool(false);
                w.pad_to_byte();
                let len = u32::try_from(section.len()).expect("tiny section");
                assert!(len < 1024);
                w.u32_field(0, 10, len);
                w.pad_to_byte();
                for &b in section {
                    w.u(8, u32::from(b));
                }
            };

        let sec0 = constant_modular_section(frame0_val);
        let sec1 = constant_modular_section(frame1_val);
        write_frame(&mut w, false, false, false, &sec0);
        write_frame(&mut w, true, clamp, true, &sec1);
        w.finish()
    }

    /// Regression for GitHub issue #4: a 2-frame Modular RGB stream with a
    /// `kMul`-blended second frame and no extra channels must read `clamp`
    /// from `BlendingInfo`, decode cleanly to completion (without misreading
    /// `is_last` and running off the end of the bitstream), and apply `clamp`
    /// to `new_sample` when set.
    #[test]
    fn modular_kmul_without_extra_channels_decodes_and_respects_clamp() {
        let stream = two_frame_modular_kmul_no_extra(128, 128, false);
        let img = decode(&stream, &Limits::default()).expect("kMul without extra channels decodes");
        assert_eq!((img.width, img.height, img.num_colour_channels), (8, 8, 3));
        assert_eq!(img.planes.len(), 3);
        let float_planes = img.float_planes.as_ref().expect("blended float planes");
        let expected = (128.0_f32 / 255.0_f32) * (128.0_f32 / 255.0_f32);
        for plane in float_planes {
            for &sample in &plane.samples {
                assert_eq!(sample, expected);
            }
        }

        // With frame 1 = 510 (> 255, i.e. 2.0 on the [0, 1] scale), `clamp`
        // distinguishes unclamped multiplication from clamping new_sample to 1.0.
        let unclamped_stream = two_frame_modular_kmul_no_extra(128, 510, false);
        let unclamped = decode(&unclamped_stream, &Limits::default()).expect("unclamped kMul");
        let unclamped_val = unclamped
            .float_planes
            .as_ref()
            .and_then(|planes| planes.first())
            .and_then(|plane| plane.samples.first())
            .copied()
            .expect("first float sample");
        let want_unclamped = (128.0_f32 / 255.0_f32) * (510.0_f32 / 255.0_f32);
        assert_eq!(unclamped_val, want_unclamped);

        let clamped_stream = two_frame_modular_kmul_no_extra(128, 510, true);
        let clamped = decode(&clamped_stream, &Limits::default()).expect("clamped kMul");
        let clamped_val = clamped
            .float_planes
            .as_ref()
            .and_then(|planes| planes.first())
            .and_then(|plane| plane.samples.first())
            .copied()
            .expect("first float sample");
        let want_clamped = 128.0_f32 / 255.0_f32;
        assert_eq!(clamped_val, want_clamped);
    }

    // -----------------------------------------------------------------
    // Task 2: HDR transfer functions + opt-in display tone mapping
    // -----------------------------------------------------------------

    #[test]
    fn tone_map_to_srgb_pq_bt2020_rolls_off_highlights_preserves_knee_and_alpha() {
        use crate::headers::colour::{ColourEncoding, CustomTransferFunction, ToneMapping};
        use crate::headers::enums::{ColourSpace, Primaries, TransferFunction, WhitePoint};
        use jpxl_core::color::{linear_to_srgb, pq_oetf_nits};
        use jpxl_core::tone_map::{DisplayToneMapOptions, ToneMapMethod};

        // 5 pixels:
        //   0: black (0 nits)
        //   1: neutral 50 nits (below 100-nit `linear_below` knee -> exact 50/250 = 0.2 linear)
        //   2: neutral 500 nits (compressed smoothly into (0.2, 1.0))
        //   3: neutral 1000 nits (peak white -> 1.0)
        //   4: saturated BT.2020 green at 400 nits (out-of-sRGB-gamut -> softly compressed)
        let nits_rgb = [
            [0.0f32, 0.0, 0.0],
            [50.0, 50.0, 50.0],
            [500.0, 500.0, 500.0],
            [1000.0, 1000.0, 1000.0],
            [0.0, 400.0, 0.0],
        ];
        let mut r = Vec::new();
        let mut g = Vec::new();
        let mut b = Vec::new();
        for [rn, gn, bn] in nits_rgb {
            r.push(pq_oetf_nits(rn));
            g.push(pq_oetf_nits(gn));
            b.push(pq_oetf_nits(bn));
        }
        let alpha_i = vec![0i32, 64, 128, 192, 255];
        let alpha_f: Vec<f32> = alpha_i.iter().map(|&v| v as f32 / 255.0).collect();

        let img = DecodedImage {
            width: 5,
            height: 1,
            planes: vec![
                Plane {
                    width: 5,
                    height: 1,
                    bits_per_sample: 16,
                    samples: vec![0; 5],
                },
                Plane {
                    width: 5,
                    height: 1,
                    bits_per_sample: 16,
                    samples: vec![0; 5],
                },
                Plane {
                    width: 5,
                    height: 1,
                    bits_per_sample: 16,
                    samples: vec![0; 5],
                },
                Plane {
                    width: 5,
                    height: 1,
                    bits_per_sample: 8,
                    samples: alpha_i.clone(),
                },
            ],
            num_colour_channels: 3,
            icc_profile: None,
            float_planes: Some(vec![
                FloatPlane {
                    width: 5,
                    height: 1,
                    samples: r,
                },
                FloatPlane {
                    width: 5,
                    height: 1,
                    samples: g,
                },
                FloatPlane {
                    width: 5,
                    height: 1,
                    samples: b,
                },
                FloatPlane {
                    width: 5,
                    height: 1,
                    samples: alpha_f.clone(),
                },
            ]),
            colour_encoding: ColourEncoding {
                all_default: false,
                want_icc: false,
                colour_space: ColourSpace::KRgb,
                white_point: WhitePoint::KD65,
                primaries: Primaries::K2100,
                tf: CustomTransferFunction::Enumerated(TransferFunction::KPq),
                ..ColourEncoding::default()
            },
            tone_mapping: ToneMapping {
                intensity_target: 1000.0,
                min_nits: 0.0,
                relative_to_max_display: false,
                linear_below: 100.0,
            },
        };

        for method in [
            ToneMapMethod::Rec2408,
            ToneMapMethod::Reinhard,
            ToneMapMethod::Hable,
        ] {
            let mapped = img
                .tone_map_to_srgb(DisplayToneMapOptions {
                    display_nits: 250.0,
                    method,
                    preserve_hue: true,
                })
                .expect("PQ BT.2020 tone map");

            assert_eq!(mapped.colour_encoding().primaries, Primaries::KSrgb);
            assert_eq!(
                mapped.colour_encoding().tf,
                CustomTransferFunction::Enumerated(TransferFunction::KSrgb)
            );
            assert_eq!(mapped.tone_mapping().intensity_target, 250.0);
            assert_eq!(mapped.planes[0].bits_per_sample, 16);
            // Alpha channel preserved untouched.
            assert_eq!(mapped.planes[3].samples, alpha_i);
            let fp = mapped.float_planes.as_ref().expect("float planes");
            assert_eq!(fp[3].samples, alpha_f);

            // Pixel 0: black -> 0.0.
            assert_eq!(fp[0].samples[0], 0.0);
            // Pixel 1: 50 nits (< 100-nit knee) -> exact linear 50/250 = 0.2 -> sRGB.
            let want_50 = linear_to_srgb(50.0 / 250.0);
            assert!(
                (fp[0].samples[1] - want_50).abs() < 2e-4,
                "{method:?}: 50-nit knee drifted: got {} want {want_50}",
                fp[0].samples[1]
            );
            // Highlight roll-off is strictly monotonic: 50 < 500 < 1000 nits, peak == 1.0.
            assert!(fp[0].samples[2] > fp[0].samples[1] && fp[0].samples[2] < 1.0);
            assert!(
                (fp[0].samples[3] - 1.0).abs() < 1e-4,
                "{method:?}: peak white = {}",
                fp[0].samples[3]
            );
            assert_eq!(mapped.planes[0].samples[3], 65535);
            // Pixel 4: BT.2020 saturated green softly compressed into [0, 1] sRGB.
            let (gr, gg, gb) = (fp[0].samples[4], fp[1].samples[4], fp[2].samples[4]);
            assert!(
                (0.0..=1.0).contains(&gr) && (0.0..=1.0).contains(&gg) && (0.0..=1.0).contains(&gb)
            );
            assert!(
                gg > gr && gg > gb,
                "{method:?}: green dominance lost ({gr}, {gg}, {gb})"
            );
        }
    }

    #[test]
    fn tone_map_to_srgb_hlg_modular_and_linear_p3_float() {
        use crate::headers::colour::{ColourEncoding, CustomTransferFunction, ToneMapping};
        use crate::headers::enums::{ColourSpace, Primaries, TransferFunction, WhitePoint};
        use jpxl_core::color::hlg_oetf;
        use jpxl_core::tone_map::DisplayToneMapOptions;

        // 10-bit modular integer-only HLG image (no `float_planes`).
        let hlg_vals = [0.0f32, hlg_oetf(0.1), hlg_oetf(0.5), hlg_oetf(1.0)];
        let q10: Vec<i32> = hlg_vals
            .iter()
            .map(|&v| (v * 1023.0).round() as i32)
            .collect();
        let hlg_img = DecodedImage {
            width: 4,
            height: 1,
            planes: vec![
                Plane {
                    width: 4,
                    height: 1,
                    bits_per_sample: 10,
                    samples: q10.clone(),
                },
                Plane {
                    width: 4,
                    height: 1,
                    bits_per_sample: 10,
                    samples: q10.clone(),
                },
                Plane {
                    width: 4,
                    height: 1,
                    bits_per_sample: 10,
                    samples: q10,
                },
            ],
            num_colour_channels: 3,
            icc_profile: None,
            float_planes: None,
            colour_encoding: ColourEncoding {
                all_default: false,
                want_icc: false,
                colour_space: ColourSpace::KRgb,
                white_point: WhitePoint::KD65,
                primaries: Primaries::K2100,
                tf: CustomTransferFunction::Enumerated(TransferFunction::KHlg),
                ..ColourEncoding::default()
            },
            tone_mapping: ToneMapping {
                intensity_target: 1000.0,
                ..ToneMapping::default()
            },
        };
        let mapped_hlg = hlg_img
            .tone_map_to_srgb(DisplayToneMapOptions::default())
            .expect("HLG tone map");
        assert_eq!(mapped_hlg.planes[0].bits_per_sample, 10);
        let fp = mapped_hlg.float_planes.as_ref().expect("float planes");
        assert_eq!(fp[0].samples[0], 0.0);
        assert!(fp[0].samples[1] > 0.0 && fp[0].samples[1] < fp[0].samples[2]);
        assert!(fp[0].samples[2] < fp[0].samples[3]);
        assert!((fp[0].samples[3] - 1.0).abs() < 1e-3);

        // 32-bit float Linear Display P3 HDR -> clamped to 16-bit integer output.
        let lin_img = DecodedImage {
            width: 2,
            height: 1,
            planes: vec![
                Plane {
                    width: 2,
                    height: 1,
                    bits_per_sample: 32,
                    samples: vec![0, 0],
                };
                3
            ],
            num_colour_channels: 3,
            icc_profile: None,
            float_planes: Some(vec![
                FloatPlane {
                    width: 2,
                    height: 1,
                    samples: vec![0.0, 1.0],
                },
                FloatPlane {
                    width: 2,
                    height: 1,
                    samples: vec![0.25, 1.0],
                },
                FloatPlane {
                    width: 2,
                    height: 1,
                    samples: vec![0.0, 1.0],
                },
            ]),
            colour_encoding: ColourEncoding {
                all_default: false,
                want_icc: false,
                colour_space: ColourSpace::KRgb,
                white_point: WhitePoint::KD65,
                primaries: Primaries::KP3,
                tf: CustomTransferFunction::Enumerated(TransferFunction::KLinear),
                ..ColourEncoding::default()
            },
            tone_mapping: ToneMapping {
                intensity_target: 4000.0,
                ..ToneMapping::default()
            },
        };
        let mapped_lin = lin_img
            .tone_map_to_srgb(DisplayToneMapOptions::default())
            .expect("Linear P3 tone map");
        assert_eq!(mapped_lin.planes[0].bits_per_sample, 16);
        assert_eq!(mapped_lin.planes[0].samples[1], 65535);
    }

    #[test]
    fn tone_map_to_srgb_sdr_pass_through_is_identity() {
        use crate::headers::colour::{ColourEncoding, ToneMapping};
        use jpxl_core::tone_map::DisplayToneMapOptions;

        let samples_u8 = [
            vec![0, 32, 128, 255],
            vec![10, 64, 180, 255],
            vec![20, 96, 220, 255],
        ];
        let img = DecodedImage {
            width: 4,
            height: 1,
            planes: samples_u8
                .iter()
                .map(|s| Plane {
                    width: 4,
                    height: 1,
                    bits_per_sample: 8,
                    samples: s.clone(),
                })
                .collect(),
            num_colour_channels: 3,
            icc_profile: None,
            float_planes: None,
            colour_encoding: ColourEncoding::default(),
            tone_mapping: ToneMapping::default(), // 255 nits
        };
        let mapped = img
            .tone_map_to_srgb(DisplayToneMapOptions {
                display_nits: 255.0,
                ..DisplayToneMapOptions::default()
            })
            .expect("SDR pass-through");
        for (c, want) in samples_u8.iter().enumerate() {
            assert_eq!(mapped.planes[c].samples, *want, "channel {c} drifted");
        }
    }

    #[test]
    fn apply_transfer_function_roundtrips_pq_and_hlg_bt2100() {
        use crate::headers::colour::{ColourEncoding, CustomTransferFunction, ToneMapping};
        use crate::headers::enums::{ColourSpace, Primaries, TransferFunction, WhitePoint};
        use jpxl_core::color::{BT2020_TO_SRGB, SRGB_TO_BT2020, apply_3x3_matrix};
        use jpxl_core::tone_map::DisplayToneMapOptions;

        // Round-trip linear sRGB (1000-nit peak) -> BT.2100 PQ/HLG via
        // `apply_transfer_function` -> linear sRGB via `tone_map_to_srgb` with
        // `display_nits == 1000.0` (pass-through).
        for tf in [TransferFunction::KPq, TransferFunction::KHlg] {
            let mut planes = crate::vardct::render::ColourPlanes {
                width: 3,
                height: 1,
                planes: [
                    vec![0.0, 0.25, 1.0],
                    vec![0.0, 0.50, 1.0],
                    vec![0.0, 0.10, 1.0],
                ],
            };
            let meta = ImageMetadata {
                colour_encoding: ColourEncoding {
                    all_default: false,
                    want_icc: false,
                    colour_space: ColourSpace::KRgb,
                    white_point: WhitePoint::KD65,
                    primaries: Primaries::K2100,
                    tf: CustomTransferFunction::Enumerated(tf),
                    ..ColourEncoding::default()
                },
                tone_mapping: ToneMapping {
                    intensity_target: 1000.0,
                    ..ToneMapping::default()
                },
                ..ImageMetadata::default()
            };
            let orig = planes.planes.clone();
            apply_transfer_function(&mut planes, &meta).expect("HDR transfer function");

            // Sanity: BT2020 matrix round-trip identity check.
            let m = apply_3x3_matrix(
                &BT2020_TO_SRGB,
                apply_3x3_matrix(&SRGB_TO_BT2020, [0.25, 0.5, 0.1]),
            );
            assert!((m[0] - 0.25).abs() < 1e-5);

            let img = DecodedImage {
                width: 3,
                height: 1,
                planes: vec![
                    Plane {
                        width: 3,
                        height: 1,
                        bits_per_sample: 16,
                        samples: vec![0; 3],
                    };
                    3
                ],
                num_colour_channels: 3,
                icc_profile: None,
                float_planes: Some(
                    planes
                        .planes
                        .into_iter()
                        .map(|samples| FloatPlane {
                            width: 3,
                            height: 1,
                            samples,
                        })
                        .collect(),
                ),
                colour_encoding: meta.colour_encoding,
                tone_mapping: meta.tone_mapping,
            };
            let round = img
                .tone_map_to_srgb(DisplayToneMapOptions {
                    display_nits: 1000.0,
                    ..DisplayToneMapOptions::default()
                })
                .expect("round-trip to 1000-nit sRGB");
            let fp = round.float_planes.as_ref().expect("float planes");
            for (c, want_plane) in orig.iter().enumerate() {
                for (px, &orig_val) in want_plane.iter().enumerate() {
                    let want = jpxl_core::color::linear_to_srgb(orig_val);
                    assert!(
                        (fp[c].samples[px] - want).abs() < 1e-4,
                        "{tf:?} px {px} c {c}: got {} want {want}",
                        fp[c].samples[px]
                    );
                }
            }
        }
    }

    #[test]
    fn check_supported_vardct_accepts_non_xyb_non_ycbcr_rgb() {
        let header = FrameHeader {
            encoding: Encoding::VarDct,
            do_ycbcr: false,
            ..FrameHeader::default()
        };
        let meta = ImageMetadata {
            xyb_encoded: false,
            ..ImageMetadata::default()
        };
        assert!(check_supported_vardct(&header, &meta).is_ok());
    }
}
