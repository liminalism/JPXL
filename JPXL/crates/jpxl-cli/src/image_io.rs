//! End-user raster-file adapters for the CLI.
//!
//! File codecs deliberately live here, not in `jpxl`, `jpxl-encode`, or
//! `jpxl-decode`: applications using raw pixel buffers should not compile a
//! PNG/JPEG/TIFF stack they never call.

use std::io::Cursor;
use std::path::Path;

use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, LumaA, Rgb, Rgba};
use jpxl_bitstream::BitReader;
use jpxl_core::limits::{AllocGuard, Limits};
use jpxl_decode::headers::enums::ExtraChannelType;

/// An RGB background in 8-bit sRGB, used only when transparency must be flattened.
pub type Background = [u8; 3];

/// Raster formats the CLI can write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasterFormat {
    Png,
    Jpeg,
    WebP,
    Tiff,
    Bmp,
    Gif,
    Ico,
    Tga,
    Qoi,
    Pgm,
    Ppm,
    Pnm,
}

impl RasterFormat {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "jpg" | "jpeg" | "jpe" => Ok(Self::Jpeg),
            "webp" => Ok(Self::WebP),
            "tif" | "tiff" => Ok(Self::Tiff),
            "bmp" => Ok(Self::Bmp),
            "gif" => Ok(Self::Gif),
            "ico" => Ok(Self::Ico),
            "tga" => Ok(Self::Tga),
            "qoi" => Ok(Self::Qoi),
            "pgm" => Ok(Self::Pgm),
            "ppm" => Ok(Self::Ppm),
            "pnm" => Ok(Self::Pnm),
            _ => Err(format!(
                "unsupported output format `{name}`; choose png, jpg, webp, tiff, bmp, gif, ico, tga, qoi, pgm, or ppm"
            )),
        }
    }

    pub fn from_path(path: &str) -> Result<Self, String> {
        let extension = Path::new(path)
            .extension()
            .and_then(|value| value.to_str())
            .ok_or_else(|| {
                format!("cannot infer the output format from `{path}`; pass `--format <name>`")
            })?;
        Self::parse(extension)
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::WebP => "webp",
            Self::Tiff => "tiff",
            Self::Bmp => "bmp",
            Self::Gif => "gif",
            Self::Ico => "ico",
            Self::Tga => "tga",
            Self::Qoi => "qoi",
            Self::Pgm => "pgm",
            Self::Ppm => "ppm",
            Self::Pnm => "pnm",
        }
    }

    const fn image_format(self) -> ImageFormat {
        match self {
            Self::Png => ImageFormat::Png,
            Self::Jpeg => ImageFormat::Jpeg,
            Self::WebP => ImageFormat::WebP,
            Self::Tiff => ImageFormat::Tiff,
            Self::Bmp => ImageFormat::Bmp,
            Self::Gif => ImageFormat::Gif,
            Self::Ico => ImageFormat::Ico,
            Self::Tga => ImageFormat::Tga,
            Self::Qoi => ImageFormat::Qoi,
            Self::Pgm | Self::Ppm | Self::Pnm => ImageFormat::Pnm,
        }
    }

    const fn supports_16_bit(self) -> bool {
        matches!(
            self,
            Self::Png | Self::Tiff | Self::Pgm | Self::Ppm | Self::Pnm
        )
    }

    const fn supports_alpha(self) -> bool {
        !matches!(self, Self::Jpeg | Self::Pgm | Self::Ppm | Self::Pnm)
    }
}

/// Parse `#RGB`, `#RRGGBB`, `RGB`, or `RRGGBB`.
pub fn parse_background(value: &str) -> Result<Background, String> {
    let value = value.trim_start_matches('#');
    let expanded;
    let hex = match value.len() {
        3 => {
            expanded = value.chars().flat_map(|c| [c, c]).collect::<String>();
            expanded.as_str()
        }
        6 => value,
        _ => return Err("background must be #RGB or #RRGGBB".to_owned()),
    };
    let mut out = [0u8; 3];
    for (index, channel) in out.iter_mut().enumerate() {
        let start = index * 2;
        *channel = u8::from_str_radix(hex.get(start..start + 2).unwrap_or_default(), 16)
            .map_err(|_| "background must contain hexadecimal digits".to_owned())?;
    }
    Ok(out)
}

/// Decode any supported raster file into the codec's validated pixel type.
pub fn decode_input(
    bytes: &[u8],
    background: Option<Background>,
) -> Result<jpxl_encode::Image, String> {
    let dynamic =
        image::load_from_memory(bytes).map_err(|error| format!("cannot decode image: {error}"))?;
    let (width, height) = (dynamic.width(), dynamic.height());

    match dynamic {
        DynamicImage::ImageLuma8(buffer) => from_u8(width, height, 1, buffer.into_raw()),
        DynamicImage::ImageRgb8(buffer) => from_u8(width, height, 3, buffer.into_raw()),
        DynamicImage::ImageLuma16(buffer) => from_u16(width, height, 1, 16, buffer.into_raw()),
        DynamicImage::ImageRgb16(buffer) => from_u16(width, height, 3, 16, buffer.into_raw()),
        DynamicImage::ImageLumaA8(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 2, u8::MAX) {
                let gray = raw
                    .chunks_exact(2)
                    .filter_map(|pixel| pixel.first().copied())
                    .collect();
                from_u8(width, height, 1, gray)
            } else if let Some(bg) = background {
                let mut rgb = Vec::with_capacity(raw.len() / 2 * 3);
                for pixel in raw.chunks_exact(2) {
                    let [gray, alpha] = pixel else { continue };
                    rgb.extend_from_slice(&[
                        composite8(*gray, bg[0], *alpha),
                        composite8(*gray, bg[1], *alpha),
                        composite8(*gray, bg[2], *alpha),
                    ]);
                }
                from_u8(width, height, 3, rgb)
            } else {
                let mut rgba = Vec::with_capacity(raw.len() * 2);
                for pixel in raw.chunks_exact(2) {
                    let [gray, alpha] = pixel else { continue };
                    rgba.extend_from_slice(&[*gray, *gray, *gray, *alpha]);
                }
                from_u8(width, height, 4, rgba)
            }
        }
        DynamicImage::ImageRgba8(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 4, u8::MAX) {
                let rgb = rgba8_to_rgb(&raw, None)?;
                from_u8(width, height, 3, rgb)
            } else if let Some(bg) = background {
                let rgb = rgba8_to_rgb(&raw, Some(bg))?;
                from_u8(width, height, 3, rgb)
            } else {
                from_u8(width, height, 4, raw)
            }
        }
        DynamicImage::ImageLumaA16(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 2, u16::MAX) {
                let gray = raw
                    .chunks_exact(2)
                    .filter_map(|pixel| pixel.first().copied())
                    .collect();
                from_u16(width, height, 1, 16, gray)
            } else if let Some(bg) = background {
                let bg = bg.map(|channel| u16::from(channel) * 257);
                let mut rgb = Vec::with_capacity(raw.len() / 2 * 3);
                for pixel in raw.chunks_exact(2) {
                    let [gray, alpha] = pixel else { continue };
                    rgb.extend_from_slice(&[
                        composite16(*gray, bg[0], *alpha),
                        composite16(*gray, bg[1], *alpha),
                        composite16(*gray, bg[2], *alpha),
                    ]);
                }
                from_u16(width, height, 3, 16, rgb)
            } else {
                let mut rgba = Vec::with_capacity(raw.len() * 2);
                for pixel in raw.chunks_exact(2) {
                    let [gray, alpha] = pixel else { continue };
                    rgba.extend_from_slice(&[*gray, *gray, *gray, *alpha]);
                }
                from_u16(width, height, 4, 16, rgba)
            }
        }
        DynamicImage::ImageRgba16(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 4, u16::MAX) {
                let rgb = rgba16_to_rgb(&raw, None)?;
                from_u16(width, height, 3, 16, rgb)
            } else if let Some(bg) = background {
                let rgb = rgba16_to_rgb(&raw, Some(bg))?;
                from_u16(width, height, 3, 16, rgb)
            } else {
                from_u16(width, height, 4, 16, raw)
            }
        }
        other => {
            // HDR/float formats are normalised by image's documented dynamic
            // conversion, then retained at 16-bit precision for JPXL.
            let rgb = other.into_rgb16().into_raw();
            from_u16(width, height, 3, 16, rgb)
        }
    }
}

fn transparency_message() -> String {
    "the JPEG XL encoder does not yet write alpha channels; pass `--background #RRGGBB` to flatten transparency explicitly".to_owned()
}

fn from_u8(
    width: u32,
    height: u32,
    channels: usize,
    raw: Vec<u8>,
) -> Result<jpxl_encode::Image, String> {
    let samples: Vec<u16> = raw.into_iter().map(u16::from).collect();
    from_u16(width, height, channels, 8, samples)
}

fn from_u16(
    width: u32,
    height: u32,
    channels: usize,
    bits_per_sample: u32,
    samples: Vec<u16>,
) -> Result<jpxl_encode::Image, String> {
    jpxl_encode::Image::from_interleaved(width, height, channels, bits_per_sample, &samples)
        .map_err(|error| error.to_string())
}

fn alpha_is_opaque<T: Copy + PartialEq>(raw: &[T], channels: usize, max: T) -> bool {
    raw.chunks_exact(channels)
        .all(|pixel| pixel.last().copied() == Some(max))
}

fn rgba8_to_rgb(raw: &[u8], background: Option<Background>) -> Result<Vec<u8>, String> {
    let opaque = alpha_is_opaque(raw, 4, u8::MAX);
    let bg = if opaque {
        [0; 3]
    } else {
        background.ok_or_else(transparency_message)?
    };
    let mut rgb = Vec::with_capacity(raw.len() / 4 * 3);
    for pixel in raw.chunks_exact(4) {
        let [red, green, blue, alpha] = pixel else {
            continue;
        };
        for (source, background) in [*red, *green, *blue].into_iter().zip(bg) {
            rgb.push(if opaque {
                source
            } else {
                composite8(source, background, *alpha)
            });
        }
    }
    Ok(rgb)
}

fn rgba16_to_rgb(raw: &[u16], background: Option<Background>) -> Result<Vec<u16>, String> {
    let opaque = alpha_is_opaque(raw, 4, u16::MAX);
    let bg8 = if opaque {
        [0; 3]
    } else {
        background.ok_or_else(transparency_message)?
    };
    let bg = bg8.map(|channel| u16::from(channel) * 257);
    let mut rgb = Vec::with_capacity(raw.len() / 4 * 3);
    for pixel in raw.chunks_exact(4) {
        let [red, green, blue, alpha] = pixel else {
            continue;
        };
        for (source, background) in [*red, *green, *blue].into_iter().zip(bg) {
            rgb.push(if opaque {
                source
            } else {
                composite16(source, background, *alpha)
            });
        }
    }
    Ok(rgb)
}

fn composite8(source: u8, background: u8, alpha: u8) -> u8 {
    let alpha = u32::from(alpha);
    let value = u32::from(source) * alpha
        + u32::from(background) * (u32::from(u8::MAX) - alpha)
        + u32::from(u8::MAX) / 2;
    u8::try_from(value / u32::from(u8::MAX)).unwrap_or(u8::MAX)
}

fn composite16(source: u16, background: u16, alpha: u16) -> u16 {
    let alpha = u64::from(alpha);
    let value = u64::from(source) * alpha
        + u64::from(background) * (u64::from(u16::MAX) - alpha)
        + u64::from(u16::MAX) / 2;
    u16::try_from(value / u64::from(u16::MAX)).unwrap_or(u16::MAX)
}

#[derive(Debug, Clone, Copy)]
struct AlphaInfo {
    plane: usize,
    associated: bool,
}

fn alpha_info(encoded: &[u8], image: &jpxl_decode::DecodedImage) -> Option<AlphaInfo> {
    if image.planes.len() <= image.num_colour_channels {
        return None;
    }
    let limits = Limits::default();
    let mut guard = AllocGuard::new(&limits);
    let codestream = if jpxl_decode::container::is_container(encoded) {
        jpxl_decode::container::extract_codestream(encoded, &mut guard).ok()?
    } else {
        encoded.to_vec()
    };
    let mut reader = BitReader::new(&codestream);
    let headers = jpxl_decode::decode_image_headers(&mut reader, &limits).ok()?;
    let (extra_index, info) = headers
        .metadata
        .ec_info
        .iter()
        .enumerate()
        .find(|(_, info)| info.channel_type == ExtraChannelType::KAlpha)?;
    let plane = image.num_colour_channels.checked_add(extra_index)?;
    image.planes.get(plane)?;
    Some(AlphaInfo {
        plane,
        associated: info.alpha_associated,
    })
}

/// Convert decoded JPEG XL pixels to a requested raster format in memory.
pub fn encode_output(
    encoded: &[u8],
    image: &jpxl_decode::DecodedImage,
    format: RasterFormat,
    background: Option<Background>,
) -> Result<Vec<u8>, String> {
    let alpha = alpha_info(encoded, image);
    if alpha.is_some() && !format.supports_alpha() && background.is_none() {
        return Err("the output format cannot store alpha; pass `--background #RRGGBB` to flatten transparency".to_owned());
    }

    let want_16 = format.supports_16_bit()
        && image
            .planes
            .iter()
            .take(image.num_colour_channels + usize::from(alpha.is_some()))
            .any(|plane| plane.bits_per_sample > 8);

    // Explicit binary Netpbm (`P5` / `P6`) bypasses `DynamicImage` and
    // `PnmEncoder` completely: write the ASCII header and raw packed samples
    // directly into a single exact-capacity buffer.
    if matches!(format, RasterFormat::Pgm | RasterFormat::Ppm) {
        return encode_pnm_direct(image, format, want_16, alpha, background);
    }

    let dynamic = if want_16 {
        dynamic16(image, alpha, background)?
    } else {
        dynamic8(image, alpha, background)?
    };

    let mut output = Cursor::new(Vec::new());
    dynamic
        .write_to(&mut output, format.image_format())
        .map_err(|error| format!("cannot encode output image: {error}"))?;
    Ok(output.into_inner())
}

/// Directly writes a binary `P5` (PGM) or `P6` (PPM) image into a single
/// pre-sized buffer without an intermediate [`DynamicImage`] allocation or
/// `Cursor<Vec<u8>>` reallocations.
///
/// Output is byte-identical to standard binary Netpbm (`P5`/`P6`, maxval `255`
/// for 8-bit or `65535` with big-endian samples for 16-bit).
fn encode_pnm_direct(
    image: &jpxl_decode::DecodedImage,
    format: RasterFormat,
    want_16: bool,
    alpha: Option<AlphaInfo>,
    background: Option<Background>,
) -> Result<Vec<u8>, String> {
    let channels = image.num_colour_channels;
    let flatten_gray_to_rgb = channels == 1 && alpha.is_some() && background.is_some();
    let output_channels = if flatten_gray_to_rgb { 3 } else { channels };
    let expected_channels = match format {
        RasterFormat::Pgm => 1,
        RasterFormat::Ppm => 3,
        _ => return Err("internal error: unexpected format for direct PNM writer".to_owned()),
    };
    if output_channels != expected_channels {
        return Err(format!(
            "cannot encode output image: {} requires {expected_channels} colour channel(s), got {output_channels}",
            if format == RasterFormat::Pgm {
                "PGM"
            } else {
                "PPM"
            }
        ));
    }

    let pixels = pixel_count(image)?;
    let magic = if format == RasterFormat::Pgm {
        "P5"
    } else {
        "P6"
    };
    let maxval: u32 = if want_16 { 65_535 } else { 255 };
    let bytes_per_sample: usize = if want_16 { 2 } else { 1 };
    let header = format!("{magic}\n{} {}\n{maxval}\n", image.width, image.height);
    let body_bytes = pixels
        .checked_mul(output_channels)
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or_else(|| "decoded image is too large for this host".to_owned())?;
    let total_bytes = header
        .len()
        .checked_add(body_bytes)
        .ok_or_else(|| "decoded image is too large for this host".to_owned())?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(header.as_bytes());

    // Fast path: opaque native-depth planes written directly with no per-sample
    // rescale division and no intermediate buffer.
    if alpha.is_none()
        && let Some(planes) = image.planes.get(..output_channels)
        && !planes
            .iter()
            .any(|plane| plane.max_value() != maxval || plane.samples.len() < pixels)
    {
        if want_16 {
            let clamp16 = |v: i32| -> u16 {
                u16::try_from(u32::try_from(v.max(0)).unwrap_or(0).min(65_535)).unwrap_or(u16::MAX)
            };
            match planes {
                [gray] => {
                    for &v in gray.samples.iter().take(pixels) {
                        out.extend_from_slice(&clamp16(v).to_be_bytes());
                    }
                }
                [r, g, b] => {
                    for ((&r, &g), &b) in r
                        .samples
                        .iter()
                        .zip(&g.samples)
                        .zip(&b.samples)
                        .take(pixels)
                    {
                        let [r0, r1] = clamp16(r).to_be_bytes();
                        let [g0, g1] = clamp16(g).to_be_bytes();
                        let [b0, b1] = clamp16(b).to_be_bytes();
                        out.extend_from_slice(&[r0, r1, g0, g1, b0, b1]);
                    }
                }
                _ => unreachable!("output_channels validated to 1 or 3"),
            }
        } else {
            let clamp8 = |v: i32| -> u8 {
                u8::try_from(u32::try_from(v.max(0)).unwrap_or(0).min(255)).unwrap_or(u8::MAX)
            };
            match planes {
                [gray] => out.extend(gray.samples.iter().take(pixels).map(|&v| clamp8(v))),
                [r, g, b] => {
                    for ((&r, &g), &b) in r
                        .samples
                        .iter()
                        .zip(&g.samples)
                        .zip(&b.samples)
                        .take(pixels)
                    {
                        out.extend_from_slice(&[clamp8(r), clamp8(g), clamp8(b)]);
                    }
                }
                _ => unreachable!("output_channels validated to 1 or 3"),
            }
        }
        debug_assert_eq!(out.len(), total_bytes);
        return Ok(out);
    }

    // General path: non-native bit depth, short plane, or alpha flattened onto
    // an explicit `--background`.
    let alpha_plane = alpha.and_then(|info| image.planes.get(info.plane));
    if want_16 {
        for index in 0..pixels {
            let alpha_value = alpha_plane.map(|plane| scaled_sample(plane, index, 65_535));
            if flatten_gray_to_rgb {
                let mut gray = image
                    .planes
                    .first()
                    .map_or(0, |plane| scaled_sample(plane, index, 65_535));
                if alpha.is_some_and(|info| info.associated) {
                    gray = unassociate(gray, alpha_value.unwrap_or(65_535), 65_535);
                }
                let bg = background.unwrap_or([0; 3]);
                let alpha_value = u16::try_from(alpha_value.unwrap_or(65_535)).unwrap_or(u16::MAX);
                for bg_ch in bg {
                    let s = composite16(
                        u16::try_from(gray).unwrap_or(u16::MAX),
                        u16::from(bg_ch) * 257,
                        alpha_value,
                    );
                    out.extend_from_slice(&s.to_be_bytes());
                }
                continue;
            }
            for (channel, plane) in image.planes.iter().take(channels).enumerate() {
                let mut value = scaled_sample(plane, index, 65_535);
                if let (Some(info), Some(a)) = (alpha, alpha_value) {
                    if info.associated {
                        value = unassociate(value, a, 65_535);
                    }
                    if let Some(bg) = background {
                        value = u32::from(composite16(
                            u16::try_from(value).unwrap_or(u16::MAX),
                            u16::from(bg.get(channel).copied().unwrap_or(0)) * 257,
                            u16::try_from(a).unwrap_or(u16::MAX),
                        ));
                    }
                }
                let s = u16::try_from(value).unwrap_or(u16::MAX);
                out.extend_from_slice(&s.to_be_bytes());
            }
        }
    } else {
        for index in 0..pixels {
            let alpha_value = alpha_plane.map(|plane| scaled_sample(plane, index, 255));
            if flatten_gray_to_rgb {
                let mut gray = image
                    .planes
                    .first()
                    .map_or(0, |plane| scaled_sample(plane, index, 255));
                if alpha.is_some_and(|info| info.associated) {
                    gray = unassociate(gray, alpha_value.unwrap_or(255), 255);
                }
                let bg = background.unwrap_or([0; 3]);
                let alpha_value = u8::try_from(alpha_value.unwrap_or(255)).unwrap_or(u8::MAX);
                for bg_ch in bg {
                    out.push(composite8(
                        u8::try_from(gray).unwrap_or(u8::MAX),
                        bg_ch,
                        alpha_value,
                    ));
                }
                continue;
            }
            for (channel, plane) in image.planes.iter().take(channels).enumerate() {
                let mut value = scaled_sample(plane, index, 255);
                if let (Some(info), Some(a)) = (alpha, alpha_value) {
                    if info.associated {
                        value = unassociate(value, a, 255);
                    }
                    if let Some(bg) = background {
                        value = u32::from(composite8(
                            u8::try_from(value).unwrap_or(u8::MAX),
                            bg.get(channel).copied().unwrap_or(0),
                            u8::try_from(a).unwrap_or(u8::MAX),
                        ));
                    }
                }
                out.push(u8::try_from(value).unwrap_or(u8::MAX));
            }
        }
    }
    debug_assert_eq!(out.len(), total_bytes);
    Ok(out)
}

fn dynamic8(
    image: &jpxl_decode::DecodedImage,
    alpha: Option<AlphaInfo>,
    background: Option<Background>,
) -> Result<DynamicImage, String> {
    let channels = image.num_colour_channels;
    let keep_alpha = alpha.is_some() && background.is_none();
    let flatten_gray_to_rgb = channels == 1 && alpha.is_some() && background.is_some();
    let output_channels = if flatten_gray_to_rgb { 3 } else { channels };
    let stride = output_channels + usize::from(keep_alpha);
    let pixels = pixel_count(image)?;
    if alpha.is_none()
        && let Some(raw) =
            interleave_native(image, pixels, 255, |v| u8::try_from(v).unwrap_or(u8::MAX))
    {
        return dynamic_from_u8(image.width, image.height, output_channels, false, raw);
    }
    let alpha_plane = alpha.and_then(|info| image.planes.get(info.plane));
    let mut raw = Vec::with_capacity(pixels.saturating_mul(stride));
    for index in 0..pixels {
        let alpha_value = alpha_plane.map(|plane| scaled_sample(plane, index, 255));
        if flatten_gray_to_rgb {
            let mut gray = image
                .planes
                .first()
                .map_or(0, |plane| scaled_sample(plane, index, 255));
            if alpha.is_some_and(|info| info.associated) {
                gray = unassociate(gray, alpha_value.unwrap_or(255), 255);
            }
            let bg = background.unwrap_or([0; 3]);
            let alpha_value = u8::try_from(alpha_value.unwrap_or(255)).unwrap_or(u8::MAX);
            for background in bg {
                raw.push(composite8(
                    u8::try_from(gray).unwrap_or(u8::MAX),
                    background,
                    alpha_value,
                ));
            }
            continue;
        }
        for (channel, plane) in image.planes.iter().take(channels).enumerate() {
            let mut value = scaled_sample(plane, index, 255);
            if let (Some(info), Some(a)) = (alpha, alpha_value) {
                if info.associated {
                    value = unassociate(value, a, 255);
                }
                if let Some(bg) = background {
                    value = u32::from(composite8(
                        u8::try_from(value).unwrap_or(u8::MAX),
                        bg.get(channel).copied().unwrap_or(0),
                        u8::try_from(a).unwrap_or(u8::MAX),
                    ));
                }
            }
            raw.push(u8::try_from(value).unwrap_or(u8::MAX));
        }
        if keep_alpha {
            raw.push(u8::try_from(alpha_value.unwrap_or(255)).unwrap_or(u8::MAX));
        }
    }
    dynamic_from_u8(image.width, image.height, output_channels, keep_alpha, raw)
}

fn dynamic16(
    image: &jpxl_decode::DecodedImage,
    alpha: Option<AlphaInfo>,
    background: Option<Background>,
) -> Result<DynamicImage, String> {
    let channels = image.num_colour_channels;
    let keep_alpha = alpha.is_some() && background.is_none();
    let flatten_gray_to_rgb = channels == 1 && alpha.is_some() && background.is_some();
    let output_channels = if flatten_gray_to_rgb { 3 } else { channels };
    let stride = output_channels + usize::from(keep_alpha);
    let pixels = pixel_count(image)?;
    if alpha.is_none()
        && let Some(raw) = interleave_native(image, pixels, 65_535, |v| {
            u16::try_from(v).unwrap_or(u16::MAX)
        })
    {
        return dynamic_from_u16(image.width, image.height, output_channels, false, raw);
    }
    let alpha_plane = alpha.and_then(|info| image.planes.get(info.plane));
    let mut raw = Vec::with_capacity(pixels.saturating_mul(stride));
    for index in 0..pixels {
        let alpha_value = alpha_plane.map(|plane| scaled_sample(plane, index, 65_535));
        if flatten_gray_to_rgb {
            let mut gray = image
                .planes
                .first()
                .map_or(0, |plane| scaled_sample(plane, index, 65_535));
            if alpha.is_some_and(|info| info.associated) {
                gray = unassociate(gray, alpha_value.unwrap_or(65_535), 65_535);
            }
            let bg = background.unwrap_or([0; 3]);
            let alpha_value = u16::try_from(alpha_value.unwrap_or(65_535)).unwrap_or(u16::MAX);
            for background in bg {
                raw.push(composite16(
                    u16::try_from(gray).unwrap_or(u16::MAX),
                    u16::from(background) * 257,
                    alpha_value,
                ));
            }
            continue;
        }
        for (channel, plane) in image.planes.iter().take(channels).enumerate() {
            let mut value = scaled_sample(plane, index, 65_535);
            if let (Some(info), Some(a)) = (alpha, alpha_value) {
                if info.associated {
                    value = unassociate(value, a, 65_535);
                }
                if let Some(bg) = background {
                    value = u32::from(composite16(
                        u16::try_from(value).unwrap_or(u16::MAX),
                        u16::from(bg.get(channel).copied().unwrap_or(0)) * 257,
                        u16::try_from(a).unwrap_or(u16::MAX),
                    ));
                }
            }
            raw.push(u16::try_from(value).unwrap_or(u16::MAX));
        }
        if keep_alpha {
            raw.push(u16::try_from(alpha_value.unwrap_or(65_535)).unwrap_or(u16::MAX));
        }
    }
    dynamic_from_u16(image.width, image.height, output_channels, keep_alpha, raw)
}

fn pixel_count(image: &jpxl_decode::DecodedImage) -> Result<usize, String> {
    usize::try_from(u64::from(image.width) * u64::from(image.height))
        .map_err(|_| "decoded image is too large for this host".to_owned())
}

/// The opaque fast path of [`dynamic8`] / [`dynamic16`]: interleaves the
/// colour planes when every one of them is already at the output depth.
///
/// At equal depth [`scaled_sample`]'s rescale is the identity —
/// `(s * m + m / 2) / m == s` for `0 <= s <= m`, because `m / 2 < m` — so
/// this is the general loop's exact result with the per-sample 64-bit
/// division removed. Returns `None` (and the caller takes the general loop)
/// for any other depth, a short plane, or a channel count other than 1 or 3.
fn interleave_native<T>(
    image: &jpxl_decode::DecodedImage,
    pixels: usize,
    target_max: u32,
    narrow: impl Fn(u32) -> T,
) -> Option<Vec<T>> {
    let channels = image.num_colour_channels;
    let planes = image.planes.get(..channels)?;
    if !matches!(channels, 1 | 3)
        || planes
            .iter()
            .any(|plane| plane.max_value() != target_max || plane.samples.len() < pixels)
    {
        return None;
    }
    let clamp = |v: i32| -> T {
        let v = u32::try_from(v.max(0)).unwrap_or(0).min(target_max);
        narrow(v)
    };
    let mut raw = Vec::with_capacity(pixels.saturating_mul(channels));
    match planes {
        [gray] => raw.extend(gray.samples.iter().take(pixels).map(|&v| clamp(v))),
        [r, g, b] => {
            for ((&r, &g), &b) in r
                .samples
                .iter()
                .zip(&g.samples)
                .zip(&b.samples)
                .take(pixels)
            {
                raw.push(clamp(r));
                raw.push(clamp(g));
                raw.push(clamp(b));
            }
        }
        _ => return None,
    }
    Some(raw)
}

fn scaled_sample(plane: &jpxl_decode::Plane, index: usize, target_max: u32) -> u32 {
    let source_max = plane.max_value().max(1);
    let sample = plane.samples.get(index).copied().unwrap_or(0);
    let sample = u64::try_from(i64::from(sample).clamp(0, i64::from(source_max))).unwrap_or(0);
    let scaled = sample * u64::from(target_max) + u64::from(source_max) / 2;
    u32::try_from(scaled / u64::from(source_max)).unwrap_or(target_max)
}

fn unassociate(value: u32, alpha: u32, max: u32) -> u32 {
    if alpha == 0 {
        return 0;
    }
    let expanded = (u64::from(value) * u64::from(max) + u64::from(alpha) / 2) / u64::from(alpha);
    u32::try_from(expanded.min(u64::from(max))).unwrap_or(max)
}

fn dynamic_from_u8(
    width: u32,
    height: u32,
    colour_channels: usize,
    alpha: bool,
    raw: Vec<u8>,
) -> Result<DynamicImage, String> {
    match (colour_channels, alpha) {
        (1, false) => {
            ImageBuffer::<Luma<u8>, _>::from_raw(width, height, raw).map(DynamicImage::ImageLuma8)
        }
        (1, true) => {
            ImageBuffer::<LumaA<u8>, _>::from_raw(width, height, raw).map(DynamicImage::ImageLumaA8)
        }
        (3, false) => {
            ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, raw).map(DynamicImage::ImageRgb8)
        }
        (3, true) => {
            ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, raw).map(DynamicImage::ImageRgba8)
        }
        _ => None,
    }
    .ok_or_else(|| "decoded image has an unsupported colour-channel layout".to_owned())
}

fn dynamic_from_u16(
    width: u32,
    height: u32,
    colour_channels: usize,
    alpha: bool,
    raw: Vec<u16>,
) -> Result<DynamicImage, String> {
    match (colour_channels, alpha) {
        (1, false) => {
            ImageBuffer::<Luma<u16>, _>::from_raw(width, height, raw).map(DynamicImage::ImageLuma16)
        }
        (1, true) => ImageBuffer::<LumaA<u16>, _>::from_raw(width, height, raw)
            .map(DynamicImage::ImageLumaA16),
        (3, false) => {
            ImageBuffer::<Rgb<u16>, _>::from_raw(width, height, raw).map(DynamicImage::ImageRgb16)
        }
        (3, true) => {
            ImageBuffer::<Rgba<u16>, _>::from_raw(width, height, raw).map(DynamicImage::ImageRgba16)
        }
        _ => None,
    }
    .ok_or_else(|| "decoded image has an unsupported colour-channel layout".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_spellings_parse() {
        assert_eq!(parse_background("#1aF"), Ok([0x11, 0xaa, 0xff]));
        assert_eq!(parse_background("102030"), Ok([0x10, 0x20, 0x30]));
        assert!(parse_background("white").is_err());
    }

    fn decoded_image(planes: Vec<Vec<i32>>, bits_per_sample: u32) -> jpxl_decode::DecodedImage {
        let num_colour_channels = planes.len();
        jpxl_decode::DecodedImage {
            width: 2,
            height: 1,
            planes: planes
                .into_iter()
                .map(|samples| jpxl_decode::Plane {
                    width: 2,
                    height: 1,
                    bits_per_sample,
                    samples,
                })
                .collect(),
            num_colour_channels,
            icc_profile: None,
            float_planes: None,
            colour_encoding: Default::default(),
            tone_mapping: Default::default(),
        }
    }

    #[test]
    fn direct_pnm_writer_produces_valid_binary_pnm_matching_pnm_encoder_pixels() {
        use image::codecs::pnm::{PnmEncoder, PnmSubtype, SampleEncoding};

        let assert_matches = |image: &jpxl_decode::DecodedImage,
                              format: RasterFormat,
                              subtype: PnmSubtype| {
            let direct = encode_output(&[], image, format, None).expect("direct pnm");
            let want_16 = image
                .planes
                .iter()
                .take(image.num_colour_channels)
                .any(|p| p.bits_per_sample > 8);
            let magic = if format == RasterFormat::Pgm {
                "P5"
            } else {
                "P6"
            };
            let maxval = if want_16 { 65_535 } else { 255 };
            let expected_header = format!("{magic}\n{} {}\n{maxval}\n", image.width, image.height);
            assert!(
                direct.starts_with(expected_header.as_bytes()),
                "unexpected PNM header"
            );

            let dynamic = if want_16 {
                dynamic16(image, None, None).expect("dynamic16")
            } else {
                dynamic8(image, None, None).expect("dynamic8")
            };
            let body_len = (image.width as usize)
                * (image.height as usize)
                * image.num_colour_channels
                * if want_16 { 2 } else { 1 };
            assert_eq!(direct.len(), expected_header.len() + body_len);

            if !want_16 {
                let mut ref_buf = Cursor::new(Vec::new());
                dynamic
                    .write_with_encoder(PnmEncoder::new(&mut ref_buf).with_subtype(subtype))
                    .expect("ref pnm");
                let ref_bytes = ref_buf.into_inner();
                assert_eq!(
                    direct.get(direct.len() - body_len..),
                    ref_bytes.get(ref_bytes.len() - body_len..),
                );
            }

            // Both 8-bit and 16-bit big-endian P5/P6 round-trip identically
            // through `image::load_from_memory`.
            let decoded_direct = image::load_from_memory(&direct).expect("decode direct PNM");
            assert_eq!(decoded_direct, dynamic);
        };

        let rgb8 = decoded_image(vec![vec![0, 255], vec![12, 128], vec![254, 1]], 8);
        assert_matches(
            &rgb8,
            RasterFormat::Ppm,
            PnmSubtype::Pixmap(SampleEncoding::Binary),
        );

        let gray8 = decoded_image(vec![vec![7, 200]], 8);
        assert_matches(
            &gray8,
            RasterFormat::Pgm,
            PnmSubtype::Graymap(SampleEncoding::Binary),
        );

        let rgb16 = decoded_image(
            vec![vec![0, 65_535], vec![256, 32_768], vec![1, 65_000]],
            16,
        );
        assert_matches(
            &rgb16,
            RasterFormat::Ppm,
            PnmSubtype::Pixmap(SampleEncoding::Binary),
        );

        let gray16 = decoded_image(vec![vec![0x1234, 0xABCD]], 16);
        assert_matches(
            &gray16,
            RasterFormat::Pgm,
            PnmSubtype::Graymap(SampleEncoding::Binary),
        );

        // Non-native bit depth (10-bit -> 16-bit rescaled).
        let rgb10 = decoded_image(vec![vec![0, 1023], vec![512, 256], vec![1, 768]], 10);
        assert_matches(
            &rgb10,
            RasterFormat::Ppm,
            PnmSubtype::Pixmap(SampleEncoding::Binary),
        );
    }

    #[test]
    fn explicit_ppm_and_pgm_requests_write_the_requested_binary_subtype() {
        assert_eq!(RasterFormat::parse("ppm"), Ok(RasterFormat::Ppm));
        assert_eq!(RasterFormat::parse("pgm"), Ok(RasterFormat::Pgm));
        assert_eq!(RasterFormat::parse("pnm"), Ok(RasterFormat::Pnm));

        let rgb = decoded_image(vec![vec![1, 2], vec![3, 4], vec![5, 6]], 8);
        let ppm = encode_output(&[], &rgb, RasterFormat::Ppm, None).expect("binary PPM");
        assert!(ppm.starts_with(b"P6\n"));

        let gray = decoded_image(vec![vec![7, 8]], 8);
        let pgm = encode_output(&[], &gray, RasterFormat::Pgm, None).expect("binary PGM");
        assert!(pgm.starts_with(b"P5\n"));
    }

    #[test]
    fn explicit_netpbm_subtype_rejects_the_wrong_channel_layout() {
        let rgb = decoded_image(vec![vec![1, 2], vec![3, 4], vec![5, 6]], 8);
        assert!(encode_output(&[], &rgb, RasterFormat::Pgm, None).is_err());

        let gray = decoded_image(vec![vec![7, 8]], 8);
        assert!(encode_output(&[], &gray, RasterFormat::Ppm, None).is_err());
    }

    #[test]
    fn opaque_png_is_a_normal_rgb_input() {
        let source = DynamicImage::ImageRgba8(
            ImageBuffer::from_raw(1, 1, vec![1, 2, 3, 255]).expect("shape"),
        );
        let mut bytes = Cursor::new(Vec::new());
        source.write_to(&mut bytes, ImageFormat::Png).expect("png");
        let image = decode_input(bytes.get_ref(), None).expect("decode PNG");
        assert_eq!(
            (image.width(), image.height(), image.num_channels()),
            (1, 1, 3)
        );
        assert_eq!(image.planes().first(), Some(&vec![1]));
        assert_eq!(image.planes().get(1), Some(&vec![2]));
        assert_eq!(image.planes().get(2), Some(&vec![3]));
    }

    #[test]
    fn transparent_input_preserves_alpha_by_default_and_flattens_with_background() {
        let source = DynamicImage::ImageRgba8(
            ImageBuffer::from_raw(1, 1, vec![255, 0, 0, 128]).expect("shape"),
        );
        let mut bytes = Cursor::new(Vec::new());
        source.write_to(&mut bytes, ImageFormat::Png).expect("png");
        let preserved = decode_input(bytes.get_ref(), None).expect("preserve alpha");
        assert_eq!(preserved.num_channels(), 4);
        assert_eq!(preserved.planes().first(), Some(&vec![255]));
        assert_eq!(preserved.planes().get(3), Some(&vec![128]));

        let flattened = decode_input(bytes.get_ref(), Some([0, 0, 0])).expect("flatten");
        assert_eq!(flattened.num_channels(), 3);
        assert_eq!(flattened.planes().first(), Some(&vec![128]));
    }
}
