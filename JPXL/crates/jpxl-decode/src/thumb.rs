//! Thumbnail fast path: an LF-only decode where it serves, else one full
//! decode, then a premultiplied-alpha FIR downscale.
//!
//! Why both paths exist (the S1 analysis, updated):
//!
//! - 18181-1 has no 1/2^k reduced-decode mode for modular frames, so modular
//!   stills always take exactly one [`decode`](crate::decode::decode).
//! - VarDCT frames carry a 1/8 LF image [`decode_lf`](crate::decode::decode_lf)
//!   decodes without touching any HF section; [`lf_serves`](crate::decode::lf_serves)
//!   routes requests the LF grid resolves, and everything else falls back to
//!   the full decode.
//! - Preview frames are separate full frames at preview geometry;
//!   [`decode`](crate::decode::decode) rejects preview-bearing streams rather
//!   than mis-decoding them. A preview-frame API would thread preview geometry
//!   through the Annex F/G frame pipeline — future work, not this module.
//!
//! Either way a thumbnail ends in one [`fast_image_resize`] box convolution
//! (or no resize when the source already fits). The filter is deliberately Box:
//! it is the same area average the scalar loops in every consumer compute
//! today, vectorized — exact coverage, no ringing, no edge blending — rather
//! than a sharper kernel that would change what a thumbnail means. The resize runs on
//! premultiplied samples ([`MulDiv`](fast_image_resize::MulDiv)) so a
//! transparent pixel's meaningless colour bytes never bleed into opaque
//! neighbours, then un-premultiplies back to straight alpha. Output is never
//! upscaled: a source that already fits is returned unchanged.
//!
//! # What this module does not do
//!
//! No colour management: bytes stay in the source encoding. sRGB-only callers
//! must gate the headers first (as the thumbnail-cache adapter does) and
//! colour-managed callers must convert afterwards. Orientation is untouched:
//! planes are consumed exactly as decoded.
//!
//! # Dependency note (AGENTS.md §6)
//!
//! [`fast_image_resize`] (and transitively thiserror/num-traits/cfg-if) is
//! optional and default-off behind `thumb`, on the same terms as the harness
//! metrics: a default build fetches nothing new. Decision recorded in
//! `docs/PLAN.md`.

use jpxl_bitstream::BitReader;
use jpxl_core::limits::{AllocGuard, Limits};

use crate::container;
use crate::decode::{DecodedImage, decode, decode_lf, lf_serves};
use crate::error::DecodeError;
use crate::headers::decode_image_headers_metered;
use crate::headers::enums::ExtraChannelType;

/// Long-edge bound for grid/display-cache thumbnails.
///
/// A convention, not a clamp: [`fit_box`] and the decode entry points accept
/// any bound (a main-image preview is view-sized), but anything filed under a
/// thumbnail cache key uses an edge at most this large.
pub const MAX_THUMB_EDGE: u32 = 512;

/// Which extra channel carries alpha, and how its colour samples are stored.
#[derive(Debug, Clone, Copy)]
pub struct ThumbAlpha {
    /// Index into `metadata.ec_info` (planes hold extras in that same order,
    /// after the colour channels).
    pub extra_index: usize,
    /// `ec_info.alpha_associated`: colour samples are already premultiplied.
    pub premultiplied: bool,
}

/// Owned straight-alpha RGBA8 thumbnail in the source colour encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThumbImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Straight-alpha RGBA8, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

/// Anything that can go wrong while producing a thumbnail.
#[derive(Debug)]
#[non_exhaustive]
pub enum ThumbError {
    /// The full decode failed.
    Decode(DecodeError),
    /// The input shape is not a thumbnailable image.
    Shape(&'static str),
    /// The resize itself failed.
    Resize(String),
}

impl core::fmt::Display for ThumbError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "{e}"),
            Self::Shape(what) => write!(f, "cannot thumbnail {what}"),
            Self::Resize(e) => write!(f, "thumbnail resize failed: {e}"),
        }
    }
}

impl std::error::Error for ThumbError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(e) => Some(e),
            Self::Shape(_) | Self::Resize(_) => None,
        }
    }
}

impl From<DecodeError> for ThumbError {
    fn from(e: DecodeError) -> Self {
        Self::Decode(e)
    }
}

/// Fits `width × height` inside `max_w × max_h`, preserving aspect ratio.
///
/// Integer floor math, each side at least 1, never larger than the source on
/// either axis. A source that already fits is returned unchanged.
#[must_use]
pub fn fit_box(width: u32, height: u32, max_w: u32, max_h: u32) -> (u32, u32) {
    let max_w = max_w.max(1);
    let max_h = max_h.max(1);
    if (width <= max_w && height <= max_h) || width == 0 || height == 0 {
        return (width, height);
    }
    // The tighter axis binds; products are u32 * u32, which cannot overflow u64.
    let tight_on_width =
        u64::from(max_w) * u64::from(height) <= u64::from(max_h) * u64::from(width);
    let (ow, oh) = if tight_on_width {
        (
            u64::from(max_w),
            u64::from(height) * u64::from(max_w) / u64::from(width),
        )
    } else {
        (
            u64::from(width) * u64::from(max_h) / u64::from(height),
            u64::from(max_h),
        )
    };
    // Each side is at most its bound, so at most u32::MAX; the fallback is unreachable.
    let ow = u32::try_from(ow.max(1)).unwrap_or(u32::MAX);
    let oh = u32::try_from(oh.max(1)).unwrap_or(u32::MAX);
    (ow, oh)
}

/// Fits `width × height` inside the square `edge × edge`. See [`fit_box`].
#[must_use]
pub fn fit_thumb(width: u32, height: u32, edge: u32) -> (u32, u32) {
    fit_box(width, height, edge, edge)
}

/// Downscales straight-alpha RGBA8 to fit `max_w × max_h` via premultiplied
/// box FIR. A source that already fits is returned unchanged (cloned).
///
/// # Errors
///
/// [`ThumbError::Shape`] if the buffer length is not `w * h * 4` or either
/// dimension is zero; [`ThumbError::Resize`] if the resizer rejects the image.
pub fn resize_rgba_box(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_w: u32,
    max_h: u32,
) -> Result<ThumbImage, ThumbError> {
    if width == 0 || height == 0 {
        return Err(ThumbError::Shape("a zero-sized raster"));
    }
    let expect = u64::from(width) * u64::from(height) * 4;
    if u64::try_from(rgba.len()).unwrap_or(u64::MAX) != expect {
        return Err(ThumbError::Shape("an RGBA buffer of the wrong length"));
    }
    let (ow, oh) = fit_box(width, height, max_w, max_h);
    if (ow, oh) == (width, height) {
        return Ok(ThumbImage {
            width,
            height,
            rgba: rgba.to_vec(),
        });
    }
    fir_premultiplied(rgba, width, height, ow, oh)
}

/// Downscales straight-alpha RGBA8 to fit the square `edge × edge`.
/// See [`resize_rgba_box`].
pub fn resize_rgba_thumb(
    rgba: &[u8],
    width: u32,
    height: u32,
    edge: u32,
) -> Result<ThumbImage, ThumbError> {
    resize_rgba_box(rgba, width, height, edge, edge)
}

/// Renders a decoded image to a straight-alpha RGBA8 thumbnail fitting
/// `max_w × max_h`.
///
/// Colour handling mirrors the established adapter contract: float planes are
/// authoritative where present (VarDCT), integer planes are scaled by their own
/// `bits_per_sample`, greyscale replicates to RGB, and the named extra channel
/// (if any) becomes alpha with subsampled-alpha coordinate rescaling. Pass
/// `None` for an opaque result.
pub fn decoded_to_rgba_box(
    image: &DecodedImage,
    alpha: Option<ThumbAlpha>,
    max_w: u32,
    max_h: u32,
) -> Result<ThumbImage, ThumbError> {
    let (width, height) = (image.width, image.height);
    if width == 0 || height == 0 {
        return Err(ThumbError::Shape("a zero-sized decode"));
    }
    if !matches!(image.num_colour_channels, 1 | 3) {
        return Err(ThumbError::Shape("a decode with 2 or 4+ colour channels"));
    }
    if image.planes.len() < image.num_colour_channels {
        return Err(ThumbError::Shape("a decode missing colour planes"));
    }
    let pixels = u64::from(width) * u64::from(height);
    for plane in image.planes.iter().take(image.num_colour_channels) {
        if plane.width != width
            || plane.height != height
            || u64::try_from(plane.samples.len()).unwrap_or(u64::MAX) != pixels
        {
            return Err(ThumbError::Shape("a decode with ragged colour planes"));
        }
    }
    if let Some(floats) = &image.float_planes {
        if floats.len() < image.num_colour_channels {
            return Err(ThumbError::Shape("a decode missing float colour planes"));
        }
        for plane in floats.iter().take(image.num_colour_channels) {
            if plane.width != width
                || plane.height != height
                || u64::try_from(plane.samples.len()).unwrap_or(u64::MAX) != pixels
            {
                return Err(ThumbError::Shape("a decode with ragged float planes"));
            }
        }
    }
    let alpha_plane = alpha.and_then(|spec| {
        image
            .planes
            .get(image.num_colour_channels + spec.extra_index)
    });
    // A declared-but-absent alpha plane means headers and planes disagree; an
    // opaque thumbnail mislabels less than a transparent-black one.
    let premultiplied = alpha.is_some_and(|spec| spec.premultiplied);
    let capacity = usize::try_from(pixels.saturating_mul(4)).unwrap_or(0);
    let mut rgba = Vec::with_capacity(capacity);
    for y in 0..height {
        for x in 0..width {
            let colour = |channel: usize| -> u8 {
                if let Some(floats) = &image.float_planes {
                    let v = floats.get(channel).map_or(0.0, |p| p.get(x, y));
                    return float_to_u8(v);
                }
                let Some(plane) = image.planes.get(channel) else {
                    return 0;
                };
                let v = plane.get(x, y).max(0);
                scale_to_u8(u32::try_from(v).unwrap_or(u32::MAX), plane.bits_per_sample)
            };
            let (r, g, b) = if image.num_colour_channels == 1 {
                let v = colour(0);
                (v, v, v)
            } else {
                (colour(0), colour(1), colour(2))
            };
            let a = alpha_plane.map_or(255, |plane| {
                // Extra planes may be subsampled; nearest rescale, as the
                // thumbnail-cache adapter has always done.
                let px = scaled_coord(x, plane.width, width);
                let py = scaled_coord(y, plane.height, height);
                let v = plane.get(px, py).max(0);
                scale_to_u8(u32::try_from(v).unwrap_or(u32::MAX), plane.bits_per_sample)
            });
            // Straight-alpha output: un-premultiply stored-premultiplied colour
            // now (the FIR pass re-premultiplies exactly once).
            let (r, g, b) = if premultiplied && alpha_plane.is_some() {
                if a == 0 {
                    (0, 0, 0)
                } else {
                    (
                        unpremultiply_channel(r, a),
                        unpremultiply_channel(g, a),
                        unpremultiply_channel(b, a),
                    )
                }
            } else {
                (r, g, b)
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    resize_rgba_box(&rgba, width, height, max_w, max_h)
}

/// Renders a decoded image to a thumbnail fitting the square `edge × edge`.
/// See [`decoded_to_rgba_box`].
pub fn decoded_to_rgba_thumb(
    image: &DecodedImage,
    alpha: Option<ThumbAlpha>,
    edge: u32,
) -> Result<ThumbImage, ThumbError> {
    decoded_to_rgba_box(image, alpha, edge, edge)
}

/// How a [`decode_thumb_detailed`] thumbnail was produced, so callers label
/// reduced previews honestly in their own metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThumbProvenance {
    /// True when the pixels came from an LF-only decode rather than a full
    /// decode plus downsample.
    pub reduced: bool,
}

/// One JXL decode, then a premultiplied FIR downscale to `edge`.
///
/// Accepts a naked codestream or a Part 2 container, like
/// [`decode`](crate::decode::decode). Alpha is discovered from the headers
/// (first `KAlpha` extra channel); preview-bearing streams fail with the same
/// typed `Unsupported` the full decode returns — there is no preview-frame
/// shortcut yet.
///
/// The decode is LF-only ([`decode_lf`](crate::decode::decode_lf)) when the
/// image has no alpha and [`lf_serves`](crate::decode::lf_serves) says the LF
/// grid resolves the request, else the honest full decode. LF failures of any
/// kind fall through to the full decode, whose error (if any) is authoritative.
pub fn decode_thumb(data: &[u8], limits: &Limits, edge: u32) -> Result<ThumbImage, ThumbError> {
    decode_thumb_detailed(data, limits, edge).map(|(thumb, _)| thumb)
}

/// [`decode_thumb`] plus [`ThumbProvenance`]: whether the pixels came from
/// the LF path or the full decode.
pub fn decode_thumb_detailed(
    data: &[u8],
    limits: &Limits,
    edge: u32,
) -> Result<(ThumbImage, ThumbProvenance), ThumbError> {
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
    let alpha = headers
        .metadata
        .ec_info
        .iter()
        .enumerate()
        .find(|(_, info)| info.channel_type == ExtraChannelType::KAlpha)
        .map(|(index, info)| ThumbAlpha {
            extra_index: index,
            premultiplied: info.alpha_associated,
        });
    let lf_image = if alpha.is_none() {
        let (full_w, full_h) = headers.oriented_dimensions();
        if lf_serves(full_w, full_h, edge, edge) {
            decode_lf(codestream, limits).ok()
        } else {
            None
        }
    } else {
        None
    };
    if let Some(image) = lf_image {
        let thumb = decoded_to_rgba_thumb(&image, None, edge)?;
        return Ok((thumb, ThumbProvenance { reduced: true }));
    }
    let image = decode(codestream, limits)?;
    let thumb = decoded_to_rgba_thumb(&image, alpha, edge)?;
    Ok((thumb, ThumbProvenance { reduced: false }))
}

/// Nearest source coordinate for a possibly subsampled plane.
fn scaled_coord(x: u32, plane_len: u32, image_len: u32) -> u32 {
    if plane_len == 0 || image_len == 0 {
        return 0;
    }
    let v = u64::from(x) * u64::from(plane_len) / u64::from(image_len);
    u32::try_from(v.min(u64::from(u32::MAX))).unwrap_or(u32::MAX)
}

/// Scale an N-bit sample to 8-bit. Same rounding as the viewer adapters:
/// round-half-up below 8 bits, rounded shift above, clamp otherwise.
fn scale_to_u8(sample: u32, bits: u32) -> u8 {
    match bits {
        0 => 0,
        1..=8 => {
            let max = (1u32 << bits) - 1;
            u8::try_from((sample.min(max) * 255 + max / 2) / max).unwrap_or(u8::MAX)
        }
        _ => {
            let shift = (bits - 8).min(31);
            let half = if shift == 0 { 0 } else { 1u32 << (shift - 1) };
            u8::try_from(sample.saturating_add(half) >> shift).unwrap_or(u8::MAX)
        }
    }
}

/// Quantize a display-range float (nominal [0, 1]) to 8-bit, round-half-up.
/// Non-finite samples are outside every legal decode; they map to 0.
fn float_to_u8(v: f32) -> u8 {
    let v = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // `v * 255.0 + 0.5` is in [0.5, 255.5]; float-to-int `as` saturates, so
    // the result is exactly the rounded byte with no wrap.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (v * 255.0 + 0.5) as u8
    }
}

/// Un-premultiply one stored-premultiplied channel by its alpha.
fn unpremultiply_channel(v: u8, a: u8) -> u8 {
    debug_assert!(a != 0);
    if a == 0 {
        return 0;
    }
    u8::try_from((u32::from(v) * 255 + u32::from(a) / 2) / u32::from(a)).unwrap_or(u8::MAX)
}

/// One premultiplied box convolution, `w × h` to `ow × oh`.
fn fir_premultiplied(
    rgba: &[u8],
    width: u32,
    height: u32,
    ow: u32,
    oh: u32,
) -> Result<ThumbImage, ThumbError> {
    use fast_image_resize::images::Image;
    use fast_image_resize::pixels::PixelType;
    use fast_image_resize::{FilterType, MulDiv, ResizeAlg, ResizeOptions, Resizer};

    let map_err = |e: fast_image_resize::ResizeError| ThumbError::Resize(e.to_string());
    let src = Image::from_vec_u8(width, height, rgba.to_vec(), PixelType::U8x4)
        .map_err(|e| ThumbError::Resize(e.to_string()))?;
    let multiply = MulDiv::default();
    let mut premultiplied = Image::new(width, height, PixelType::U8x4);
    multiply
        .multiply_alpha(&src, &mut premultiplied)
        .map_err(|e| ThumbError::Resize(e.to_string()))?;
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Box));
    let mut small = Image::new(ow, oh, PixelType::U8x4);
    resizer
        .resize(&premultiplied, &mut small, &options)
        .map_err(map_err)?;
    let mut straight = Image::new(ow, oh, PixelType::U8x4);
    multiply
        .divide_alpha(&small, &mut straight)
        .map_err(|e| ThumbError::Resize(e.to_string()))?;
    Ok(ThumbImage {
        width: ow,
        height: oh,
        rgba: straight.buffer().to_vec(),
    })
}
