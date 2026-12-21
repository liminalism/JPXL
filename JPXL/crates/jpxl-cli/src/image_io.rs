//! End-user raster-file adapters for the CLI.
//!
//! File codecs deliberately live here, not in `jpxl`, `jpxl-encode`, or
//! `jpxl-decode`: applications using raw pixel buffers should not compile a
//! PNG/JPEG/TIFF stack they never call.

use std::collections::VecDeque;
use std::io::Cursor;
use std::path::Path;
use std::sync::mpsc;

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

/// Decoded raster input preserving native 8-bit interleaved buffers without
/// widening to `Vec<u16>` and planar `Vec<i32>` when lossy paths consume
/// interleaved bytes directly.
pub enum DecodedInput {
    Rgb8 {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    Gray8 {
        width: u32,
        height: u32,
        gray: Vec<u8>,
    },
    Rgba8 {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
    Image(jpxl_encode::Image),
}

impl DecodedInput {
    pub fn width(&self) -> u32 {
        match self {
            Self::Rgb8 { width, .. } | Self::Gray8 { width, .. } | Self::Rgba8 { width, .. } => {
                *width
            }
            Self::Image(img) => img.width(),
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::Rgb8 { height, .. } | Self::Gray8 { height, .. } | Self::Rgba8 { height, .. } => {
                *height
            }
            Self::Image(img) => img.height(),
        }
    }

    pub fn num_channels(&self) -> usize {
        match self {
            Self::Gray8 { .. } => 1,
            Self::Rgb8 { .. } => 3,
            Self::Rgba8 { .. } => 4,
            Self::Image(img) => img.num_channels(),
        }
    }

    pub fn bits_per_sample(&self) -> u32 {
        match self {
            Self::Rgb8 { .. } | Self::Gray8 { .. } | Self::Rgba8 { .. } => 8,
            Self::Image(img) => img.bits_per_sample(),
        }
    }

    pub fn into_image(self) -> Result<jpxl_encode::Image, String> {
        match self {
            Self::Rgb8 { width, height, rgb } => from_u8(width, height, 3, rgb),
            Self::Gray8 {
                width,
                height,
                gray,
            } => from_u8(width, height, 1, gray),
            Self::Rgba8 {
                width,
                height,
                rgba,
            } => from_u8(width, height, 4, rgba),
            Self::Image(img) => Ok(img),
        }
    }
}

/// Fast-path parser for standard binary 8-bit Netpbm (`P5`/`P6`, `maxval == 255`),
/// avoiding `image` crate overhead and intermediate widening copies.
fn try_decode_netpbm8(bytes: &[u8]) -> Option<DecodedInput> {
    let (channels, rest) = match bytes.get(..2) {
        Some(b"P5") => (1usize, bytes.get(2..)?),
        Some(b"P6") => (3usize, bytes.get(2..)?),
        _ => return None,
    };
    let mut cursor = 0usize;
    let mut fields = [0u32; 3];
    for field in &mut fields {
        while let Some(&b) = rest.get(cursor) {
            if b.is_ascii_whitespace() {
                cursor += 1;
            } else if b == b'#' {
                while let Some(&c) = rest.get(cursor) {
                    cursor += 1;
                    if c == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
        let start = cursor;
        while let Some(&b) = rest.get(cursor) {
            if b.is_ascii_digit() {
                cursor += 1;
            } else {
                break;
            }
        }
        if start == cursor {
            return None;
        }
        let s = core::str::from_utf8(rest.get(start..cursor)?).ok()?;
        *field = s.parse::<u32>().ok()?;
        // Standard binary Netpbm separates the maxval token from raw sample
        // bytes with exactly one whitespace byte.
        if !rest.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            return None;
        }
        cursor += 1;
    }
    let [width, height, maxval] = fields;
    if width == 0 || height == 0 || maxval != 255 {
        return None;
    }
    let needed = usize::try_from(
        u64::from(width)
            .checked_mul(u64::from(height))?
            .checked_mul(channels as u64)?,
    )
    .ok()?;
    let body = rest.get(cursor..)?;
    if body.len() < needed {
        return None;
    }
    let raw = body.get(..needed)?.to_vec();
    if channels == 3 {
        Some(DecodedInput::Rgb8 {
            width,
            height,
            rgb: raw,
        })
    } else {
        Some(DecodedInput::Gray8 {
            width,
            height,
            gray: raw,
        })
    }
}

/// Decode any supported raster file, keeping 8-bit inputs in their native
/// interleaved `Vec<u8>` buffer to avoid redundant widening and planar copies.
pub fn decode_input_fast(
    bytes: &[u8],
    background: Option<Background>,
) -> Result<DecodedInput, String> {
    if let Some(fast) = try_decode_netpbm8(bytes) {
        return Ok(fast);
    }
    let dynamic =
        image::load_from_memory(bytes).map_err(|error| format!("cannot decode image: {error}"))?;
    let (width, height) = (dynamic.width(), dynamic.height());

    match dynamic {
        DynamicImage::ImageLuma8(buffer) => Ok(DecodedInput::Gray8 {
            width,
            height,
            gray: buffer.into_raw(),
        }),
        DynamicImage::ImageRgb8(buffer) => Ok(DecodedInput::Rgb8 {
            width,
            height,
            rgb: buffer.into_raw(),
        }),
        DynamicImage::ImageLuma16(buffer) => {
            from_u16(width, height, 1, 16, buffer.into_raw()).map(DecodedInput::Image)
        }
        DynamicImage::ImageRgb16(buffer) => {
            from_u16(width, height, 3, 16, buffer.into_raw()).map(DecodedInput::Image)
        }
        DynamicImage::ImageLumaA8(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 2, u8::MAX) {
                let gray = raw
                    .chunks_exact(2)
                    .filter_map(|pixel| pixel.first().copied())
                    .collect();
                Ok(DecodedInput::Gray8 {
                    width,
                    height,
                    gray,
                })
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
                Ok(DecodedInput::Rgb8 { width, height, rgb })
            } else {
                let mut rgba = Vec::with_capacity(raw.len() * 2);
                for pixel in raw.chunks_exact(2) {
                    let [gray, alpha] = pixel else { continue };
                    rgba.extend_from_slice(&[*gray, *gray, *gray, *alpha]);
                }
                Ok(DecodedInput::Rgba8 {
                    width,
                    height,
                    rgba,
                })
            }
        }
        DynamicImage::ImageRgba8(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 4, u8::MAX) {
                let rgb = rgba8_to_rgb(&raw, None)?;
                Ok(DecodedInput::Rgb8 { width, height, rgb })
            } else if let Some(bg) = background {
                let rgb = rgba8_to_rgb(&raw, Some(bg))?;
                Ok(DecodedInput::Rgb8 { width, height, rgb })
            } else {
                Ok(DecodedInput::Rgba8 {
                    width,
                    height,
                    rgba: raw,
                })
            }
        }
        DynamicImage::ImageLumaA16(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 2, u16::MAX) {
                let gray = raw
                    .chunks_exact(2)
                    .filter_map(|pixel| pixel.first().copied())
                    .collect();
                from_u16(width, height, 1, 16, gray).map(DecodedInput::Image)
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
                from_u16(width, height, 3, 16, rgb).map(DecodedInput::Image)
            } else {
                let mut rgba = Vec::with_capacity(raw.len() * 2);
                for pixel in raw.chunks_exact(2) {
                    let [gray, alpha] = pixel else { continue };
                    rgba.extend_from_slice(&[*gray, *gray, *gray, *alpha]);
                }
                from_u16(width, height, 4, 16, rgba).map(DecodedInput::Image)
            }
        }
        DynamicImage::ImageRgba16(buffer) => {
            let raw = buffer.into_raw();
            if alpha_is_opaque(&raw, 4, u16::MAX) {
                let rgb = rgba16_to_rgb(&raw, None)?;
                from_u16(width, height, 3, 16, rgb).map(DecodedInput::Image)
            } else if let Some(bg) = background {
                let rgb = rgba16_to_rgb(&raw, Some(bg))?;
                from_u16(width, height, 3, 16, rgb).map(DecodedInput::Image)
            } else {
                from_u16(width, height, 4, 16, raw).map(DecodedInput::Image)
            }
        }
        other => {
            // HDR/float formats are normalised by image's documented dynamic
            // conversion, then retained at 16-bit precision for JPXL.
            let rgb = other.into_rgb16().into_raw();
            from_u16(width, height, 3, 16, rgb).map(DecodedInput::Image)
        }
    }
}

/// Decode any supported raster file into the codec's validated pixel type.
pub fn decode_input(
    bytes: &[u8],
    background: Option<Background>,
) -> Result<jpxl_encode::Image, String> {
    decode_input_fast(bytes, background)?.into_image()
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

const ALPHA_FORMAT_ERROR: &str =
    "the output format cannot store alpha; pass `--background #RRGGBB` to flatten transparency";

/// The fixed intermediate chunk of the serial [`write_ppm_stream`] path: one
/// reusable ~64 KiB buffer, so peak RSS is independent of the frame size.
const STREAM_CHUNK: usize = 64 * 1024;

/// Pixels per job on the pipelined path; each worker owns one reusable buffer.
const PARALLEL_CHUNK_PIXELS: usize = 128 * 1024;

/// Below this side length the serial path wins: thread setup and the extra
/// buffers would cost more than the overlap saves.
const PARALLEL_MIN_SIDE: u32 = 512;

/// Workers are capped; more would only add buffers without more I/O overlap.
const MAX_WORKERS: usize = 3;

/// A fully validated, allocation-free description of an 8-bit opaque native
/// RGB PPM frame: the narrow streaming writer needs nothing else.
pub struct PpmStreamPlan<'a> {
    width: u32,
    height: u32,
    pixels: usize,
    red: &'a jpxl_decode::Plane,
    green: &'a jpxl_decode::Plane,
    blue: &'a jpxl_decode::Plane,
}

/// Plans the narrow streaming fast path: exactly `PPM`, 3 colour planes and no
/// extra plane (never alpha), every plane natively 8-bit, and dimensions that
/// fit the plane lengths. Any other input keeps the buffered writers.
///
/// This runs before any output is opened, so an alpha-bearing or malformed
/// frame is rejected without truncating an existing file.
pub fn plan_stream_output<'a>(
    encoded: &[u8],
    image: &'a jpxl_decode::DecodedImage,
    format: RasterFormat,
    background: Option<Background>,
) -> Result<Option<PpmStreamPlan<'a>>, String> {
    let alpha = alpha_info(encoded, image);
    if alpha.is_some() && !format.supports_alpha() && background.is_none() {
        return Err(ALPHA_FORMAT_ERROR.to_owned());
    }
    let want_16 = format.supports_16_bit()
        && image
            .planes
            .iter()
            .take(image.num_colour_channels + usize::from(alpha.is_some()))
            .any(|plane| plane.bits_per_sample > 8);
    // Three planes is not enough: they must be the three colour channels, or a
    // gray frame with two extras would be streamed as bogus R/G/B.
    if format != RasterFormat::Ppm
        || want_16
        || alpha.is_some()
        || image.num_colour_channels != 3
        || image.planes.len() != 3
    {
        return Ok(None);
    }
    let pixels = pixel_count(image)?;
    let [red, green, blue] = image.planes.as_slice() else {
        return Ok(None);
    };
    let native = |plane: &jpxl_decode::Plane| {
        plane.max_value() == u32::from(u8::MAX) && plane.samples.len() >= pixels
    };
    if !(native(red) && native(green) && native(blue)) {
        return Ok(None);
    }
    Ok(Some(PpmStreamPlan {
        width: image.width,
        height: image.height,
        pixels,
        red,
        green,
        blue,
    }))
}

/// Streams the planned frame: `P6` header, then interleaved clamped pixels.
///
/// Small frames and single-core hosts keep the serial 64 KiB path; otherwise
/// the interleave runs on up to [`MAX_WORKERS`] scoped workers while the main
/// thread writes their buffers in exact order, so only a handful of chunk
/// buffers are ever live. Every sample is already 0..=255 at native depth, so
/// the only work is the interleave, which the zipped iterators let LLVM
/// auto-vectorize.
pub fn write_ppm_stream<W: std::io::Write + ?Sized>(
    plan: PpmStreamPlan<'_>,
    out: &mut W,
) -> std::io::Result<()> {
    writeln!(out, "P6\n{} {}\n255", plan.width, plan.height)?;
    let workers = pipeline_workers(plan.width, plan.height);
    if workers == 0 {
        write_ppm_serial(&plan, out)
    } else {
        write_ppm_pipelined(&plan, out, workers)
    }
}

/// Worker count for the pipelined path; `0` keeps the serial path (small frame
/// or a single core).
fn pipeline_workers(width: u32, height: u32) -> usize {
    if width < PARALLEL_MIN_SIDE || height < PARALLEL_MIN_SIDE {
        return 0;
    }
    let available = match std::thread::available_parallelism() {
        Ok(count) => count.get(),
        Err(_) => 1,
    };
    available.saturating_sub(1).min(MAX_WORKERS)
}

/// Serial path: one reusable fixed buffer, RSS independent of the frame size.
fn write_ppm_serial<W: std::io::Write + ?Sized>(
    plan: &PpmStreamPlan<'_>,
    out: &mut W,
) -> std::io::Result<()> {
    let mut chunk = [0u8; STREAM_CHUNK];
    let mut start = 0;
    while start < plan.pixels {
        let take = (plan.pixels - start).min(STREAM_CHUNK / 3);
        let body = chunk
            .get_mut(..take * 3)
            .ok_or_else(|| std::io::Error::other("stream chunk exceeds the fixed buffer"))?;
        interleave(plan, start, body);
        out.write_all(body)?;
        start += take;
    }
    Ok(())
}

/// Interleaves and clamps the pixels starting at `start` into RGB triples.
fn interleave(plan: &PpmStreamPlan<'_>, start: usize, body: &mut [u8]) {
    let red = plan.red.samples.get(start..).unwrap_or_default();
    let green = plan.green.samples.get(start..).unwrap_or_default();
    let blue = plan.blue.samples.get(start..).unwrap_or_default();
    for (rgb, ((&red, &green), &blue)) in body
        .chunks_exact_mut(3)
        .zip(red.iter().zip(green).zip(blue))
    {
        rgb.copy_from_slice(&[clamp8(red), clamp8(green), clamp8(blue)]);
    }
}

/// One worker's channels: jobs in, filled buffers out, spent buffers back.
struct StreamWorker {
    work: mpsc::Sender<usize>,
    done: mpsc::Receiver<Vec<u8>>,
    recycle: mpsc::Sender<Vec<u8>>,
}

/// Pipelined path: workers interleave chunk `index` into their own reusable
/// buffer; the main thread writes buffer `0`, `1`, ... in order and recycles
/// each one. At most one job per worker is in flight, so memory stays bounded.
fn write_ppm_pipelined<W: std::io::Write + ?Sized>(
    plan: &PpmStreamPlan<'_>,
    out: &mut W,
    count: usize,
) -> std::io::Result<()> {
    if count == 0 {
        return write_ppm_serial(plan, out);
    }
    let chunks = plan.pixels.div_ceil(PARALLEL_CHUNK_PIXELS);
    std::thread::scope(|scope| {
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            let (work, work_rx) = mpsc::channel();
            let (done_tx, done) = mpsc::channel();
            let (recycle, recycle_rx) = mpsc::channel();
            scope.spawn(move || stream_worker(plan, &work_rx, &done_tx, &recycle_rx));
            workers.push(StreamWorker {
                work,
                done,
                recycle,
            });
        }
        let mut pending = VecDeque::new();
        let mut result = Ok(());
        for index in 0..chunks {
            let slot = index % count;
            let Some(worker) = workers.get(slot) else {
                break;
            };
            if worker.work.send(index).is_err() {
                break;
            }
            pending.push_back(slot);
            if pending.len() >= count
                && let Err(error) = drain_stream(&mut workers, &mut pending, out)
            {
                result = Err(error);
                break;
            }
        }
        while result.is_ok() && !pending.is_empty() {
            if let Err(error) = drain_stream(&mut workers, &mut pending, out) {
                result = Err(error);
            }
        }
        // `workers` drops here: every channel closes, so no worker can stay
        // blocked in `recv`/`send` and `scope` joins them without deadlocking.
        result
    })
}

/// Writes the oldest in-flight buffer, then recycles it to its worker.
fn drain_stream<W: std::io::Write + ?Sized>(
    workers: &mut [StreamWorker],
    pending: &mut VecDeque<usize>,
    out: &mut W,
) -> std::io::Result<()> {
    let Some(slot) = pending.pop_front() else {
        return Ok(());
    };
    let Some(worker) = workers.get_mut(slot) else {
        return Ok(());
    };
    let buffer = worker
        .done
        .recv()
        .map_err(|_| std::io::Error::other("PPM stream worker stopped"))?;
    out.write_all(&buffer)?;
    let _ = worker.recycle.send(buffer);
    Ok(())
}

/// Worker body: fill the owned buffer, hand it over, wait for it back.
fn stream_worker(
    plan: &PpmStreamPlan<'_>,
    work: &mpsc::Receiver<usize>,
    done: &mpsc::Sender<Vec<u8>>,
    recycle: &mpsc::Receiver<Vec<u8>>,
) {
    let mut buffer = Vec::new();
    while let Ok(index) = work.recv() {
        let start = index.saturating_mul(PARALLEL_CHUNK_PIXELS);
        let len = plan.pixels.saturating_sub(start).min(PARALLEL_CHUNK_PIXELS);
        buffer.resize(len.saturating_mul(3), 0);
        interleave(plan, start, &mut buffer);
        if done.send(buffer).is_err() {
            return;
        }
        let Ok(spent) = recycle.recv() else {
            return;
        };
        buffer = spent;
    }
}

/// Clamps one decoded sample to an 8-bit output level.
fn clamp8(value: i32) -> u8 {
    u8::try_from(u32::try_from(value.max(0)).unwrap_or(0).min(255)).unwrap_or(u8::MAX)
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
        return Err(ALPHA_FORMAT_ERROR.to_owned());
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
            match planes {
                [gray] => out.extend(gray.samples.iter().take(pixels).map(|&v| clamp8(v))),
                [r, g, b] => {
                    // A fixed-length destination lets LLVM interleave without a
                    // per-pixel capacity check. The body size was checked above.
                    out.resize(total_bytes, 0);
                    let (_, body) = out.split_at_mut(header.len());
                    for (rgb, ((&r, &g), &b)) in body
                        .chunks_exact_mut(3)
                        .zip(r.samples.iter().zip(&g.samples).zip(&b.samples))
                    {
                        rgb.copy_from_slice(&[clamp8(r), clamp8(g), clamp8(b)]);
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
    fn streaming_ppm_matches_encode_output_across_chunks_and_clamp() {
        // 24 000 pixels = 72 000 body bytes: more than one 64 KiB chunk, with a
        // partial final chunk. Out-of-range samples exercise the clamp and the
        // planes differ so a swapped channel would be caught.
        let (width, height) = (200u32, 120u32);
        let pixels = usize::try_from(width * height).expect("fits");
        let plane = |offset: i32| -> Vec<i32> {
            (0..pixels)
                .map(|i| i32::try_from(i).unwrap_or(0) * 5 + offset - 7)
                .collect()
        };
        let samples = [plane(0), plane(31), plane(200)];
        let mut image = decoded_image(samples.to_vec(), 8);
        image.width = width;
        image.height = height;
        for plane in &mut image.planes {
            plane.width = width;
            plane.height = height;
        }
        assert!(pixels * 3 > STREAM_CHUNK);
        let red = image.planes.first().expect("red plane");
        assert!(red.samples.iter().any(|&v| !(0..=255).contains(&v)));

        let plan = plan_stream_output(&[], &image, RasterFormat::Ppm, None)
            .expect("plan ppm")
            .expect("stream plan");
        let mut streamed = Vec::new();
        write_ppm_stream(plan, &mut streamed).expect("stream ppm");
        let header = format!("P6\n{width} {height}\n255\n");
        assert!(streamed.starts_with(header.as_bytes()));
        assert_eq!(streamed.len(), header.len() + pixels * 3);
        assert_eq!(
            streamed,
            encode_output(&[], &image, RasterFormat::Ppm, None).expect("buffered ppm")
        );

        // Alpha-bearing frames never take the streaming path.
        image.num_colour_channels = 4;
        image.planes.push(jpxl_decode::Plane {
            width,
            height,
            bits_per_sample: 8,
            samples: vec![255; pixels],
        });
        assert!(
            plan_stream_output(&[], &image, RasterFormat::Ppm, None)
                .expect("plan with alpha")
                .is_none()
        );
    }

    #[test]
    fn stream_plan_rejects_gray_with_two_extra_channels() {
        // 1 colour channel + 2 extras is still three planes, but not RGB.
        let mut image = decoded_image(vec![vec![10, 20], vec![30, 40], vec![50, 60]], 8);
        image.num_colour_channels = 1;
        assert!(
            plan_stream_output(&[], &image, RasterFormat::Ppm, None)
                .expect("plan gray+extras")
                .is_none()
        );
    }

    /// A large RGB frame whose planes are native 8-bit, differ per channel and
    /// include out-of-range samples, so a swapped channel or a missed clamp
    /// would show up in the differential comparison.
    fn rgb_image(width: u32, height: u32) -> jpxl_decode::DecodedImage {
        let pixels = usize::try_from(width).expect("width fits")
            * usize::try_from(height).expect("height fits");
        let plane = |offset: i32| -> Vec<i32> {
            (0..pixels)
                .map(|i| i32::try_from(i % 4096).unwrap_or(0) * 3 + offset - 11)
                .collect()
        };
        let mut image = decoded_image(vec![plane(0), plane(37), plane(211)], 8);
        image.width = width;
        image.height = height;
        for plane in &mut image.planes {
            plane.width = width;
            plane.height = height;
        }
        image
    }

    fn ppm_plan(image: &jpxl_decode::DecodedImage) -> PpmStreamPlan<'_> {
        plan_stream_output(&[], image, RasterFormat::Ppm, None)
            .expect("plan ppm")
            .expect("stream plan")
    }

    #[test]
    fn pipelined_ppm_matches_serial_and_buffered_with_odd_final_chunk() {
        // 600x520 = 312 000 pixels: two full 128k-pixel chunks plus an odd
        // final one, above the 512x512 parallel threshold.
        let (width, height) = (600u32, 520u32);
        let image = rgb_image(width, height);
        let plan = ppm_plan(&image);
        assert_eq!(plan.pixels / PARALLEL_CHUNK_PIXELS, 2);
        assert_ne!(plan.pixels % PARALLEL_CHUNK_PIXELS, 0);

        let header = format!("P6\n{width} {height}\n255\n");
        let mut serial = header.clone().into_bytes();
        write_ppm_serial(&plan, &mut serial).expect("serial ppm");

        let buffered = encode_output(&[], &image, RasterFormat::Ppm, None).expect("buffered ppm");
        assert_eq!(serial, buffered);

        for workers in [1usize, 2, 3] {
            let mut pipelined = header.clone().into_bytes();
            write_ppm_pipelined(&plan, &mut pipelined, workers).expect("pipelined ppm");
            assert_eq!(pipelined, buffered, "{workers} worker(s)");
        }
    }

    #[test]
    fn pipelined_path_is_reserved_for_large_multicore_frames() {
        assert_eq!(pipeline_workers(511, 4096), 0);
        assert_eq!(pipeline_workers(4096, 511), 0);
        assert!(pipeline_workers(1024, 1024) <= MAX_WORKERS);
    }

    #[test]
    fn streaming_ppm_writes_to_locked_stdout_through_a_dyn_writer() {
        // Mirrors `main`: the plan is streamed into `&mut dyn Write`, here the
        // locked stdout (captured by the test harness). The frame is large
        // enough to take the pipelined path on a multicore host.
        let image = rgb_image(600, 520);
        let plan = ppm_plan(&image);
        let mut stdout = std::io::stdout().lock();
        let out: &mut dyn std::io::Write = &mut stdout;
        write_ppm_stream(plan, out).expect("stdout ppm");
    }

    #[test]
    fn pipelined_ppm_propagates_writer_errors_without_deadlock() {
        struct FailingWriter {
            remaining: usize,
        }
        impl std::io::Write for FailingWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.remaining == 0 {
                    return Err(std::io::Error::other("disk full"));
                }
                let take = buf.len().min(self.remaining);
                self.remaining -= take;
                Ok(take)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // Enough pixels for the threaded path; the writer fails part-way
        // through the first buffer, while the other workers still hold jobs.
        let image = rgb_image(600, 520);
        let plan = ppm_plan(&image);
        let mut writer = FailingWriter { remaining: 64 };
        let error = write_ppm_pipelined(&plan, &mut writer, 3).expect_err("writer must fail");
        assert_eq!(error.kind(), std::io::ErrorKind::Other);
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
