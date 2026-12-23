//! Source-only work, done once.
//!
//! Every candidate an encoder search scores is compared against the same
//! source, so everything the metric derives from the source alone — its
//! pyramid, its opponent-colour planes, and (optionally) their blurred means
//! and second moments — is computed once and retained.

use crate::bands::{BAND_ROWS, band_of, mutable_bands};
use crate::blur::Blur;
use crate::executor::BandExecutor;
use crate::{LinearRgbView, MIN_DIMENSION, MetricError, SCALES, color, pyramid};

/// Pixel count at or above which the evaluator switches to the lifetime-first,
/// release-early path instead of retaining allocations between probes.
///
/// Raised from 8 MP to 24 MP on 2026-08-31 (operator-approved memory trade).
/// The 12 MP anchor now keeps its allocations across probes: measured
/// -8.9% wall at 6 threads and -10.2% at 4, for a peak of 2.40 GiB against
/// 1.98 GiB before. This was tried once before and reverted when the win read
/// as only 4-6%; that measurement was taken on a loaded host, and re-measuring
/// it pinned and interleaved put the real figure at the operator's 10% bar.
///
/// The cost scales with the frame, so note what this admits: between 8 and
/// 24 MP the quality path now runs at roughly 210 bytes per pixel rather than
/// 173, which puts a 24 MP source near 5 GB. Sources above the cap keep the
/// bounded path, which is what stops a 50 MP encode from reaching the ~12 GB
/// that once OOM-killed a 31 GB host
/// (@jpegxl-rs.observation.pqc-memory-50mp-oom-2026-08-22).
/// Pixel count at or above which `PrecomputedReference::from_compact_scale0`
/// skips precomputing blurred `mu`/`s11` moments on Scales `1..5` so very large
/// frames (e.g. 15.5 MP) retain their strict `<= 40 B/px` peak-RSS envelope.
/// At or below `8 MP`, Scales `1..5` total `~1/3` of Scale-0 pixels (`~8 B/px`,
/// `+16 MiB` at 1080p) and eliminate 40% of scale `1..5` recursive IIR blur
/// work on every probe and surrogate call bit-identically.
#[cfg(feature = "evaluator")]
pub(crate) const SCALE1_MOMENTS_PIXEL_CAP: u64 = 2_500_000;

/// Pixel count at or above which the evaluator switches to the lifetime-first,
/// release-early and strip-streamed path instead of retaining full-resolution
/// intermediate planes between probes.
///
/// Lowered from 1 MP to 250 KP in Pass 5D so sub-1 MP P0 frames also clear
/// the P4 `<= 1.25x cjxl` peak-RSS bar with zero quality or bit-identity drift.
pub(crate) const LOW_MEMORY_PIXELS: u64 = 250_000;

/// How much of the source-only work the reference retains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceRetention {
    /// Keep the positive-XYB planes and their blurred mean and second moment
    /// at every scale (≈ 9 planes × 4/3 of the source size in `f32`). A
    /// candidate then pays only its own blurs.
    Moments,
    /// Keep only the positive-XYB planes (≈ 3 planes × 4/3), or a compact
    /// integer backing for scale 0; the source's blurs are recomputed for
    /// every candidate. Bounded memory for large frames.
    PlanesOnly,
}

impl ReferenceRetention {
    /// Pixel count above which [`Self::default_for`] chooses
    /// [`Self::PlanesOnly`].
    pub const MOMENTS_PIXEL_CAP: u64 = 250_000;

    /// [`Self::Moments`] up to [`Self::MOMENTS_PIXEL_CAP`] pixels, else
    /// [`Self::PlanesOnly`].
    #[must_use]
    pub const fn default_for(width: u32, height: u32) -> Self {
        if (width as u64) * (height as u64) <= Self::MOMENTS_PIXEL_CAP {
            Self::Moments
        } else {
            Self::PlanesOnly
        }
    }
}

/// Compact backing for scale 0 when full-resolution positive-XYB `f32` planes
/// are not retained (`3 B/px` for 8-bit sRGB or `6 B/px` for 16-bit sRGB vs
/// `12 B/px` for `3 × f32`).
#[cfg(feature = "evaluator")]
#[derive(Debug, Clone)]
pub(crate) enum CompactScale0 {
    /// Interleaved 8-bit sRGB samples plus the exact 256-entry linear LUT.
    Srgb8 {
        rgb: std::sync::Arc<[u8]>,
        lut: Box<[f32; 256]>,
    },
    /// 8-bit grayscale sRGB samples (`1 B/px`) plus the exact 256-entry LUT.
    Gray8 {
        gray: std::sync::Arc<[u8]>,
        lut: Box<[f32; 256]>,
    },
    /// Interleaved `1..=16`-bit sRGB samples plus the exact linear LUT.
    Srgb16 {
        rgb: std::sync::Arc<[u16]>,
        bits_per_sample: u32,
        lut: std::borrow::Cow<'static, [f32]>,
    },
    /// Interleaved 8-bit sRGBA samples composited on-the-fly over the
    /// deterministic dual-tone 8x8 neutral checkerboard (`0.25` / `0.75`).
    Rgba8 {
        rgba: std::sync::Arc<[u8]>,
        width: usize,
        premultiplied: bool,
        lut: Box<[f32; 256]>,
    },
    /// Interleaved `1..=16`-bit sRGBA samples composited on-the-fly over the
    /// deterministic dual-tone 8x8 neutral checkerboard (`0.25` / `0.75`).
    Rgba16 {
        rgba: std::sync::Arc<[u16]>,
        width: usize,
        bits_per_sample: u32,
        premultiplied: bool,
        lut: std::borrow::Cow<'static, [f32]>,
    },
}

#[cfg(feature = "evaluator")]
impl CompactScale0 {
    pub(crate) fn retained_bytes(&self) -> usize {
        match self {
            Self::Srgb8 { rgb, .. } => rgb.len(),
            Self::Gray8 { gray, .. } => gray.len(),
            Self::Srgb16 { rgb, .. } => rgb.len().saturating_mul(core::mem::size_of::<u16>()),
            Self::Rgba8 { rgba, .. } => rgba.len(),
            Self::Rgba16 { rgba, .. } => rgba.len().saturating_mul(core::mem::size_of::<u16>()),
        }
    }

    /// Converts one contiguous sub-slice starting at `px_off` into positive XYB.
    #[allow(
        clippy::indexing_slicing,
        reason = "u8 index into [f32; 256] LUT is statically in bounds"
    )]
    pub(crate) fn fill_positive_xyb_subslice(
        &self,
        px_off: usize,
        rp: &mut [f32],
        gp: &mut [f32],
        bp: &mut [f32],
    ) {
        match self {
            Self::Srgb8 { rgb, lut } => {
                let s0 = px_off.saturating_mul(3);
                let s1 = s0.saturating_add(rp.len().saturating_mul(3)).min(rgb.len());
                if let Some(src) = rgb.get(s0..s1) {
                    let lut = lut.as_ref();
                    let n = (src.len() / 3).min(rp.len()).min(gp.len()).min(bp.len());
                    let quads = n / 4;
                    for q in 0..quads {
                        let si = q * 12;
                        let di = q * 4;
                        rp[di] = lut[usize::from(src[si])];
                        gp[di] = lut[usize::from(src[si + 1])];
                        bp[di] = lut[usize::from(src[si + 2])];
                        rp[di + 1] = lut[usize::from(src[si + 3])];
                        gp[di + 1] = lut[usize::from(src[si + 4])];
                        bp[di + 1] = lut[usize::from(src[si + 5])];
                        rp[di + 2] = lut[usize::from(src[si + 6])];
                        gp[di + 2] = lut[usize::from(src[si + 7])];
                        bp[di + 2] = lut[usize::from(src[si + 8])];
                        rp[di + 3] = lut[usize::from(src[si + 9])];
                        gp[di + 3] = lut[usize::from(src[si + 10])];
                        bp[di + 3] = lut[usize::from(src[si + 11])];
                    }
                    for i in (quads * 4)..n {
                        let si = i * 3;
                        rp[i] = lut[usize::from(src[si])];
                        gp[i] = lut[usize::from(src[si + 1])];
                        bp[i] = lut[usize::from(src[si + 2])];
                    }
                }
            }
            Self::Gray8 { gray, lut } => {
                let s1 = px_off.saturating_add(rp.len()).min(gray.len());
                if let Some(src) = gray.get(px_off..s1) {
                    let lut = lut.as_ref();
                    for (((&g, rv), gv), bv) in src
                        .iter()
                        .zip(rp.iter_mut())
                        .zip(gp.iter_mut())
                        .zip(bp.iter_mut())
                    {
                        let v = lut[usize::from(g)];
                        *rv = v;
                        *gv = v;
                        *bv = v;
                    }
                }
            }
            Self::Srgb16 {
                rgb,
                bits_per_sample,
                lut,
            } => {
                let clamped_bits = (*bits_per_sample).clamp(1, 16);
                let max = f32::from(u16::MAX).min(((1u32 << clamped_bits) - 1) as f32);
                let s0 = px_off.saturating_mul(3);
                let s1 = s0.saturating_add(rp.len().saturating_mul(3)).min(rgb.len());
                if let Some(src) = rgb.get(s0..s1) {
                    for (((px, rv), gv), bv) in src
                        .chunks_exact(3)
                        .zip(rp.iter_mut())
                        .zip(gp.iter_mut())
                        .zip(bp.iter_mut())
                    {
                        if let [cr, cg, cb] = *px {
                            let lookup = |v: u16| {
                                lut.get(usize::from(v)).copied().unwrap_or_else(|| {
                                    jpxl_core::color::srgb_to_linear(f32::from(v) / max)
                                })
                            };
                            *rv = lookup(cr);
                            *gv = lookup(cg);
                            *bv = lookup(cb);
                        }
                    }
                }
            }
            Self::Rgba8 {
                rgba,
                width,
                premultiplied,
                lut,
            } => {
                let w = (*width).max(1);
                let s0 = px_off.saturating_mul(4);
                let s1 = s0
                    .saturating_add(rp.len().saturating_mul(4))
                    .min(rgba.len());
                if let Some(src) = rgba.get(s0..s1) {
                    let lut = lut.as_ref();
                    let premul = *premultiplied;
                    for (local_i, (((px, rv), gv), bv)) in src
                        .chunks_exact(4)
                        .zip(rp.iter_mut())
                        .zip(gp.iter_mut())
                        .zip(bp.iter_mut())
                        .enumerate()
                    {
                        if let [cr, cg, cb, ca] = *px {
                            let r = lut[usize::from(cr)];
                            let g = lut[usize::from(cg)];
                            let b = lut[usize::from(cb)];
                            if ca == 255 {
                                *rv = r;
                                *gv = g;
                                *bv = b;
                            } else {
                                let a = (f32::from(ca) / 255.0).clamp(0.0, 1.0);
                                let abs_i = px_off + local_i;
                                let x = abs_i % w;
                                let y = abs_i / w;
                                let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
                                    0.25f32
                                } else {
                                    0.75f32
                                };
                                let oma = (1.0 - a) * bg;
                                if premul {
                                    *rv = r + oma;
                                    *gv = g + oma;
                                    *bv = b + oma;
                                } else {
                                    *rv = r * a + oma;
                                    *gv = g * a + oma;
                                    *bv = b * a + oma;
                                }
                            }
                        }
                    }
                }
            }
            Self::Rgba16 {
                rgba,
                width,
                bits_per_sample,
                premultiplied,
                lut,
            } => {
                let w = (*width).max(1);
                let clamped_bits = (*bits_per_sample).clamp(1, 16);
                let max = f32::from(u16::MAX).min(((1u32 << clamped_bits) - 1) as f32);
                let max_u16 = u16::try_from(((1u32 << clamped_bits) - 1).min(u32::from(u16::MAX)))
                    .unwrap_or(u16::MAX);
                let s0 = px_off.saturating_mul(4);
                let s1 = s0
                    .saturating_add(rp.len().saturating_mul(4))
                    .min(rgba.len());
                if let Some(src) = rgba.get(s0..s1) {
                    let premul = *premultiplied;
                    for (local_i, (((px, rv), gv), bv)) in src
                        .chunks_exact(4)
                        .zip(rp.iter_mut())
                        .zip(gp.iter_mut())
                        .zip(bp.iter_mut())
                        .enumerate()
                    {
                        if let [cr, cg, cb, ca] = *px {
                            let lookup = |v: u16| {
                                lut.get(usize::from(v)).copied().unwrap_or_else(|| {
                                    jpxl_core::color::srgb_to_linear(f32::from(v) / max)
                                })
                            };
                            let r = lookup(cr);
                            let g = lookup(cg);
                            let b = lookup(cb);
                            if ca >= max_u16 {
                                *rv = r;
                                *gv = g;
                                *bv = b;
                            } else {
                                let a = (f32::from(ca) / max).clamp(0.0, 1.0);
                                let abs_i = px_off + local_i;
                                let x = abs_i % w;
                                let y = abs_i / w;
                                let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
                                    0.25f32
                                } else {
                                    0.75f32
                                };
                                let oma = (1.0 - a) * bg;
                                if premul {
                                    *rv = r + oma;
                                    *gv = g + oma;
                                    *bv = b + oma;
                                } else {
                                    *rv = r * a + oma;
                                    *gv = g * a + oma;
                                    *bv = b * a + oma;
                                }
                            }
                        }
                    }
                }
            }
        }
        color::planes_to_positive_xyb_in_place(rp, gp, bp);
    }

    /// Materialises positive-XYB planes for rows `row0..row0 + rows` of a
    /// `width`-wide frame into `dst` (sized to `rows * width` per channel),
    /// bit-identical to full-frame deinterleave + `planes_to_positive_xyb`.
    pub(crate) fn fill_positive_xyb_batch(
        &self,
        width: usize,
        row0: usize,
        rows: usize,
        dst: &mut [Vec<f32>; 3],
        executor: &dyn BandExecutor,
    ) {
        let pixels = width.saturating_mul(rows);
        for plane in dst.iter_mut() {
            crate::bands::shaped_in_place(plane, pixels);
        }
        if pixels == 0 {
            return;
        }
        let start_px = row0.saturating_mul(width);
        let [x, y, b] = dst;
        let sub_rows = rows.div_ceil(4).max(1);
        let sub_len = width.saturating_mul(sub_rows);
        let bands = mutable_bands(
            vec![x.as_mut_slice(), y.as_mut_slice(), b.as_mut_slice()],
            sub_len,
        );
        executor.run(bands.len(), &|index| {
            let Some(mut outs) = bands.take(index) else {
                return;
            };
            if outs.len() != 3 {
                return;
            }
            let bp = outs.pop().unwrap_or(&mut []);
            let gp = outs.pop().unwrap_or(&mut []);
            let rp = outs.pop().unwrap_or(&mut []);
            let px_off = start_px.saturating_add(index.saturating_mul(sub_len));
            self.fill_positive_xyb_subslice(px_off, rp, gp, bp);
        });
    }
}

/// The source at one pyramid scale.
#[derive(Debug, Clone)]
pub struct ReferenceScale {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Positive-XYB planes (X', Y', B'). Empty on scale 0 when `compact_scale0`
    /// is populated on [`PrecomputedReference`].
    pub(crate) xyb: [Vec<f32>; 3],
    /// Blurred planes, when retained.
    pub(crate) mu: Option<[Vec<f32>; 3]>,
    /// Blurred squared planes, when retained.
    pub(crate) s11: Option<[Vec<f32>; 3]>,
}

impl ReferenceScale {
    /// Effective retention for this specific pyramid scale.
    #[inline]
    pub(crate) const fn effective_retention(&self) -> ReferenceRetention {
        if self.mu.is_some() && self.s11.is_some() {
            ReferenceRetention::Moments
        } else {
            ReferenceRetention::PlanesOnly
        }
    }
}

/// The precomputed source side of every comparison.
#[derive(Debug, Clone)]
pub struct PrecomputedReference {
    width: u32,
    height: u32,
    retention: ReferenceRetention,
    scales: Vec<ReferenceScale>,
    #[cfg(feature = "evaluator")]
    compact_scale0: Option<CompactScale0>,
}

impl PrecomputedReference {
    /// Prepares `source` for repeated comparison.
    ///
    /// # Errors
    ///
    /// [`MetricError::TooSmall`] when either dimension is below
    /// [`MIN_DIMENSION`].
    pub fn new(
        source: LinearRgbView<'_>,
        retention: ReferenceRetention,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        let (width, height) = (source.width(), source.height());
        if width < MIN_DIMENSION || height < MIN_DIMENSION {
            return Err(MetricError::TooSmall { width, height });
        }
        let mut scales = Vec::with_capacity(SCALES);
        let mut prev: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut cur: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut w = usize::try_from(width).unwrap_or(usize::MAX);
        let mut h = usize::try_from(height).unwrap_or(usize::MAX);
        let mut blurs = [Blur::new(), Blur::new()];
        let low_memory = u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS;
        for scale in 0..SCALES {
            if scale > 0 {
                // The metric keeps halving while the *current* scale is at
                // least 8 in both dimensions, so the last scale evaluated may
                // itself be smaller than 8 (a 256x192 source ends at 8x6).
                if w < MIN_DIMENSION as usize || h < MIN_DIMENSION as usize {
                    break;
                }
                let (nw, nh) = (pyramid::half(w), pyramid::half(h));
                core::mem::swap(&mut prev, &mut cur);
                let [pr, pg, pb] = &prev;
                let src: [&[f32]; 3] = if scale == 1 {
                    [source.r(), source.g(), source.b()]
                } else {
                    [pr, pg, pb]
                };
                downscale_planes(src, w, h, &mut cur, executor);
                w = nw;
                h = nh;
            }
            let src: [&[f32]; 3] = if scale == 0 {
                [source.r(), source.g(), source.b()]
            } else {
                let [cr, cg, cb] = &cur;
                [cr, cg, cb]
            };
            let mut xyb = [
                vec![0.0f32; w * h],
                vec![0.0f32; w * h],
                vec![0.0f32; w * h],
            ];
            convert_planes(src, &mut xyb, w, executor);
            let (mu, s11) = match retention {
                ReferenceRetention::PlanesOnly => (None, None),
                ReferenceRetention::Moments => {
                    let mut mu = [
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                    ];
                    let mut s11 = [
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                    ];
                    for ((plane, mu), s11) in xyb.iter().zip(mu.iter_mut()).zip(s11.iter_mut()) {
                        blur_moments(&mut blurs, plane, mu, s11, w, h, executor, low_memory);
                    }
                    (Some(mu), Some(s11))
                }
            };
            scales.push(ReferenceScale {
                width: w,
                height: h,
                xyb,
                mu,
                s11,
            });
        }
        Ok(Self {
            width,
            height,
            retention,
            scales,
            #[cfg(feature = "evaluator")]
            compact_scale0: None,
        })
    }

    /// Prepares an owned source, reusing its RGB allocations for the retained
    /// positive-XYB planes.
    #[cfg(feature = "evaluator")]
    pub(crate) fn new_owned(
        width: u32,
        height: u32,
        source: [Vec<f32>; 3],
        retention: ReferenceRetention,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        {
            let [r, g, b] = &source;
            let view = LinearRgbView::new(width, height, r, g, b)?;
            if view.width() < MIN_DIMENSION || view.height() < MIN_DIMENSION {
                return Err(MetricError::TooSmall {
                    width: view.width(),
                    height: view.height(),
                });
            }
        }

        let mut scales = Vec::with_capacity(SCALES);
        let mut current = Some(source);
        let mut w = usize::try_from(width).unwrap_or(usize::MAX);
        let mut h = usize::try_from(height).unwrap_or(usize::MAX);
        let mut blurs = [Blur::new(), Blur::new()];
        let low_memory = u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS;
        for scale in 0..SCALES {
            let Some(mut rgb) = current.take() else {
                break;
            };
            let next =
                if scale + 1 < SCALES && w >= MIN_DIMENSION as usize && h >= MIN_DIMENSION as usize
                {
                    let [r, g, b] = &rgb;
                    let mut next = [Vec::new(), Vec::new(), Vec::new()];
                    downscale_planes([r, g, b], w, h, &mut next, executor);
                    Some(next)
                } else {
                    None
                };
            convert_planes_in_place(&mut rgb, w, executor);
            let xyb = rgb;
            let (mu, s11) = match retention {
                ReferenceRetention::PlanesOnly => (None, None),
                ReferenceRetention::Moments => {
                    let mut mu = [
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                    ];
                    let mut s11 = [
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                        vec![0.0f32; w * h],
                    ];
                    for ((plane, mu), s11) in xyb.iter().zip(mu.iter_mut()).zip(s11.iter_mut()) {
                        blur_moments(&mut blurs, plane, mu, s11, w, h, executor, low_memory);
                    }
                    (Some(mu), Some(s11))
                }
            };
            scales.push(ReferenceScale {
                width: w,
                height: h,
                xyb,
                mu,
                s11,
            });
            current = next;
            if current.is_none() {
                break;
            }
            w = pyramid::half(w);
            h = pyramid::half(h);
        }
        Ok(Self {
            width,
            height,
            retention,
            scales,
            compact_scale0: None,
        })
    }

    /// Prepares a compact `PlanesOnly` reference directly from interleaved
    /// 8-bit sRGB without ever allocating full-resolution `f32` scale-0
    /// planes. Scale-1 linear RGB is downscaled directly from `rgb` via the
    /// exact 256-entry LUT, and scale-0 positive-XYB batches are materialised
    /// on the fly during streamed scoring.
    #[cfg(feature = "evaluator")]
    pub(crate) fn from_srgb8_compact(
        width: u32,
        height: u32,
        rgb: std::sync::Arc<[u8]>,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        if width < MIN_DIMENSION || height < MIN_DIMENSION {
            return Err(MetricError::TooSmall { width, height });
        }
        let expected_pixels = u64::from(width).saturating_mul(u64::from(height));
        if rgb.len() as u64 != expected_pixels.saturating_mul(3) {
            return Err(MetricError::PlaneLength {
                expected: expected_pixels,
                found: (rgb.len() / 3) as u64,
            });
        }
        let lut: Box<[f32; 256]> = Box::new(core::array::from_fn(|v| {
            jpxl_core::color::srgb_to_linear(v as f32 / 255.0)
        }));
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let s1 = downscale_srgb8_to_scale1(&rgb, &lut, w, h, executor);
        let compact = CompactScale0::Srgb8 { rgb, lut };
        Self::from_compact_scale0(width, height, compact, s1, executor)
    }

    /// Prepares a compact `PlanesOnly` reference directly from 8-bit grayscale
    /// (`1 B/px`) without expanding to 3-channel RGB or retaining full-res `f32`.
    #[cfg(feature = "evaluator")]
    pub(crate) fn from_gray8_compact(
        width: u32,
        height: u32,
        gray: std::sync::Arc<[u8]>,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        if width < MIN_DIMENSION || height < MIN_DIMENSION {
            return Err(MetricError::TooSmall { width, height });
        }
        let expected_pixels = u64::from(width).saturating_mul(u64::from(height));
        if gray.len() as u64 != expected_pixels {
            return Err(MetricError::PlaneLength {
                expected: expected_pixels,
                found: gray.len() as u64,
            });
        }
        let lut: Box<[f32; 256]> = Box::new(core::array::from_fn(|v| {
            jpxl_core::color::srgb_to_linear(v as f32 / 255.0)
        }));
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let s1 = downscale_gray8_to_scale1(&gray, &lut, w, h, executor);
        let compact = CompactScale0::Gray8 { gray, lut };
        Self::from_compact_scale0(width, height, compact, s1, executor)
    }

    /// Prepares a compact `PlanesOnly` reference directly from interleaved
    /// `1..=16`-bit sRGB without allocating full-resolution `f32` scale-0
    /// planes.
    #[cfg(feature = "evaluator")]
    pub(crate) fn from_srgb16_compact(
        width: u32,
        height: u32,
        rgb: std::sync::Arc<[u16]>,
        bits_per_sample: u32,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        if width < MIN_DIMENSION || height < MIN_DIMENSION {
            return Err(MetricError::TooSmall { width, height });
        }
        let expected_pixels = u64::from(width).saturating_mul(u64::from(height));
        if rgb.len() as u64 != expected_pixels.saturating_mul(3) {
            return Err(MetricError::PlaneLength {
                expected: expected_pixels,
                found: (rgb.len() / 3) as u64,
            });
        }
        let clamped_bits = bits_per_sample.clamp(1, 16);
        let max = f32::from(u16::MAX).min(((1u32 << clamped_bits) - 1) as f32);
        let lut: std::borrow::Cow<'static, [f32]> = if clamped_bits == 16 {
            std::borrow::Cow::Borrowed(jpxl_core::color::srgb16_to_linear_lut().as_slice())
        } else {
            std::borrow::Cow::Owned(
                (0..(1usize << clamped_bits))
                    .map(|v| jpxl_core::color::srgb_to_linear(v as f32 / max))
                    .collect(),
            )
        };
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let s1 = downscale_srgb16_to_scale1(&rgb, &lut, max, w, h, executor);
        let compact = CompactScale0::Srgb16 {
            rgb,
            bits_per_sample,
            lut,
        };
        Self::from_compact_scale0(width, height, compact, s1, executor)
    }

    /// Prepares a compact `PlanesOnly` reference directly from interleaved
    /// 8-bit sRGBA (composited on-the-fly over the deterministic checkerboard)
    /// without retaining full-resolution `f32` scale-0 planes.
    #[cfg(feature = "evaluator")]
    pub(crate) fn from_rgba8_compact(
        width: u32,
        height: u32,
        rgba: std::sync::Arc<[u8]>,
        premultiplied: bool,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        if width < MIN_DIMENSION || height < MIN_DIMENSION {
            return Err(MetricError::TooSmall { width, height });
        }
        let expected_pixels = u64::from(width).saturating_mul(u64::from(height));
        if rgba.len() as u64 != expected_pixels.saturating_mul(4) {
            return Err(MetricError::PlaneLength {
                expected: expected_pixels,
                found: (rgba.len() / 4) as u64,
            });
        }
        let lut: Box<[f32; 256]> = Box::new(core::array::from_fn(|v| {
            jpxl_core::color::srgb_to_linear(v as f32 / 255.0)
        }));
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let s1 = downscale_rgba8_to_scale1(&rgba, &lut, premultiplied, w, h, executor);
        let compact = CompactScale0::Rgba8 {
            rgba,
            width: w,
            premultiplied,
            lut,
        };
        Self::from_compact_scale0(width, height, compact, s1, executor)
    }

    /// Prepares a compact `PlanesOnly` reference directly from interleaved
    /// `1..=16`-bit sRGBA (composited on-the-fly over the deterministic
    /// checkerboard) without retaining full-resolution `f32` scale-0 planes.
    #[cfg(feature = "evaluator")]
    pub(crate) fn from_rgba16_compact(
        width: u32,
        height: u32,
        rgba: std::sync::Arc<[u16]>,
        bits_per_sample: u32,
        premultiplied: bool,
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        if width < MIN_DIMENSION || height < MIN_DIMENSION {
            return Err(MetricError::TooSmall { width, height });
        }
        let expected_pixels = u64::from(width).saturating_mul(u64::from(height));
        if rgba.len() as u64 != expected_pixels.saturating_mul(4) {
            return Err(MetricError::PlaneLength {
                expected: expected_pixels,
                found: (rgba.len() / 4) as u64,
            });
        }
        let clamped_bits = bits_per_sample.clamp(1, 16);
        let max = f32::from(u16::MAX).min(((1u32 << clamped_bits) - 1) as f32);
        let lut: std::borrow::Cow<'static, [f32]> = if clamped_bits == 16 {
            std::borrow::Cow::Borrowed(jpxl_core::color::srgb16_to_linear_lut().as_slice())
        } else {
            std::borrow::Cow::Owned(
                (0..(1usize << clamped_bits))
                    .map(|v| jpxl_core::color::srgb_to_linear(v as f32 / max))
                    .collect(),
            )
        };
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let s1 = downscale_rgba16_to_scale1(&rgba, &lut, max, premultiplied, w, h, executor);
        let compact = CompactScale0::Rgba16 {
            rgba,
            width: w,
            bits_per_sample,
            premultiplied,
            lut,
        };
        Self::from_compact_scale0(width, height, compact, s1, executor)
    }

    #[cfg(feature = "evaluator")]
    fn from_compact_scale0(
        width: u32,
        height: u32,
        compact: CompactScale0,
        scale1_rgb: [Vec<f32>; 3],
        executor: &dyn BandExecutor,
    ) -> Result<Self, MetricError> {
        let w0 = usize::try_from(width).unwrap_or(usize::MAX);
        let h0 = usize::try_from(height).unwrap_or(usize::MAX);
        let total_pixels = u64::from(width).saturating_mul(u64::from(height));
        let retain_scale1_moments = total_pixels <= SCALE1_MOMENTS_PIXEL_CAP;
        let low_memory = total_pixels >= LOW_MEMORY_PIXELS;
        let mut blurs = [Blur::new(), Blur::new()];
        let mut scales = Vec::with_capacity(SCALES);
        scales.push(ReferenceScale {
            width: w0,
            height: h0,
            xyb: [Vec::new(), Vec::new(), Vec::new()],
            mu: None,
            s11: None,
        });
        let mut w = pyramid::half(w0);
        let mut h = pyramid::half(h0);
        let mut current = Some(scale1_rgb);
        for scale in 1..SCALES {
            let Some(mut rgb) = current.take() else {
                break;
            };
            let next =
                if scale + 1 < SCALES && w >= MIN_DIMENSION as usize && h >= MIN_DIMENSION as usize
                {
                    let [r, g, b] = &rgb;
                    let mut next = [Vec::new(), Vec::new(), Vec::new()];
                    downscale_planes([r, g, b], w, h, &mut next, executor);
                    Some(next)
                } else {
                    None
                };
            convert_planes_in_place(&mut rgb, w, executor);
            let (mu, s11) = if retain_scale1_moments {
                let len = w.saturating_mul(h);
                let mut mu = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
                let mut s11 = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
                for ((plane, mu_p), s11_p) in rgb.iter().zip(mu.iter_mut()).zip(s11.iter_mut()) {
                    blur_moments(&mut blurs, plane, mu_p, s11_p, w, h, executor, low_memory);
                }
                (Some(mu), Some(s11))
            } else {
                (None, None)
            };
            scales.push(ReferenceScale {
                width: w,
                height: h,
                xyb: rgb,
                mu,
                s11,
            });
            current = next;
            if current.is_none() {
                break;
            }
            w = pyramid::half(w);
            h = pyramid::half(h);
        }
        Ok(Self {
            width,
            height,
            retention: ReferenceRetention::PlanesOnly,
            scales,
            compact_scale0: Some(compact),
        })
    }

    /// Materialises full-resolution scale-0 positive-XYB planes if this
    /// reference uses a compact integer backing (needed by the Hybrid ringing
    /// mask or non-streamed paths).
    #[cfg(feature = "evaluator")]
    pub(crate) fn ensure_scale0_planes(&mut self, executor: &dyn BandExecutor) {
        let Some(compact) = self.compact_scale0.take() else {
            return;
        };
        let Some(scale0) = self.scales.first_mut() else {
            return;
        };
        if !scale0.xyb[0].is_empty() {
            return;
        }
        let (w, h) = (scale0.width, scale0.height);
        let mut planes = [
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
        ];
        compact.fill_positive_xyb_batch(w, 0, h, &mut planes, executor);
        scale0.xyb = planes;
    }

    /// Compact integer backing for scale 0, when full `f32` planes are not retained.
    #[cfg(feature = "evaluator")]
    pub(crate) const fn compact_scale0(&self) -> Option<&CompactScale0> {
        self.compact_scale0.as_ref()
    }

    /// Source width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Source height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// What was retained.
    #[must_use]
    pub const fn retention(&self) -> ReferenceRetention {
        self.retention
    }

    /// Number of pyramid scales the source supports (at most [`SCALES`]).
    #[must_use]
    pub fn scale_count(&self) -> usize {
        self.scales.len()
    }

    /// Bytes of `f32` sample storage retained.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        let plane_bytes: usize = self
            .scales
            .iter()
            .map(|s| {
                let mut bytes = 0usize;
                for p in &s.xyb {
                    bytes = bytes.saturating_add(p.len() * core::mem::size_of::<f32>());
                }
                if let Some(ref mu) = s.mu {
                    for p in mu {
                        bytes = bytes.saturating_add(p.len() * core::mem::size_of::<f32>());
                    }
                }
                if let Some(ref s11) = s.s11 {
                    for p in s11 {
                        bytes = bytes.saturating_add(p.len() * core::mem::size_of::<f32>());
                    }
                }
                bytes
            })
            .sum();
        #[cfg(feature = "evaluator")]
        let compact_bytes = self
            .compact_scale0
            .as_ref()
            .map_or(0, CompactScale0::retained_bytes);
        #[cfg(not(feature = "evaluator"))]
        let compact_bytes = 0;
        plane_bytes.saturating_add(compact_bytes)
    }

    pub(crate) fn scales(&self) -> &[ReferenceScale] {
        &self.scales
    }
}

/// Downscales three planes by two, one executor item per plane.
pub(crate) fn downscale_planes(
    src: [&[f32]; 3],
    in_w: usize,
    in_h: usize,
    dst: &mut [Vec<f32>; 3],
    executor: &dyn BandExecutor,
) {
    let out_len = pyramid::half(in_w) * pyramid::half(in_h);
    for plane in dst.iter_mut() {
        crate::bands::zeroed_in_place(plane, out_len);
    }
    let [d0, d1, d2] = dst;
    let items = crate::bands::Handoff::new(vec![
        (src[0], d0.as_mut_slice()),
        (src[1], d1.as_mut_slice()),
        (src[2], d2.as_mut_slice()),
    ]);
    executor.run(items.len(), &|index| {
        if let Some((input, output)) = items.take(index) {
            pyramid::downscale_by_2(input, in_w, in_h, output);
        }
    });
}

/// Converts three linear-RGB planes to positive XYB in row bands.
pub(crate) fn convert_planes(
    src: [&[f32]; 3],
    dst: &mut [Vec<f32>; 3],
    width: usize,
    executor: &dyn BandExecutor,
) {
    let band_len = width.saturating_mul(BAND_ROWS);
    let [x, y, b] = dst;
    let bands = mutable_bands(
        vec![x.as_mut_slice(), y.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(outs) = bands.take(index) else {
            return;
        };
        let mut outs = outs.into_iter();
        let (Some(x), Some(y), Some(b)) = (outs.next(), outs.next(), outs.next()) else {
            return;
        };
        color::planes_to_positive_xyb(
            band_of(src[0], index, band_len),
            band_of(src[1], index, band_len),
            band_of(src[2], index, band_len),
            x,
            y,
            b,
        );
    });
}

/// Converts three owned linear-RGB planes to positive XYB in place.
///
/// Each fixed row band is converted through [`color::planes_to_positive_xyb`]
/// into small temporary outputs before those results replace its RGB samples.
/// This keeps the arithmetic identical to [`convert_planes`] without needing
/// another three full-frame destination planes.
#[cfg(feature = "evaluator")]
pub(crate) fn convert_planes_in_place(
    planes: &mut [Vec<f32>; 3],
    width: usize,
    executor: &dyn BandExecutor,
) {
    let band_len = width.saturating_mul(BAND_ROWS);
    let [r, g, b] = planes;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut planes) = bands.take(index) else {
            return;
        };
        if planes.len() != 3 {
            return;
        }
        let b = planes.pop().unwrap_or(&mut []);
        let g = planes.pop().unwrap_or(&mut []);
        let r = planes.pop().unwrap_or(&mut []);
        color::planes_to_positive_xyb_in_place(r, g, b);
    });
}

/// Blurs a plane and its square (the mean and the second moment) as two
/// executor items.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blur_moments(
    blurs: &mut [Blur; 2],
    plane: &[f32],
    mu: &mut [f32],
    s11: &mut [f32],
    width: usize,
    height: usize,
    executor: &dyn BandExecutor,
    low_memory: bool,
) {
    let [b0, b1] = blurs;
    if low_memory {
        b0.blur_plane(plane, mu, width, height, executor);
        b0.blur_product_plane(plane, plane, s11, width, height, executor);
        return;
    }
    enum Job<'a> {
        Plane(&'a mut Blur, &'a [f32], &'a mut [f32]),
        Product(&'a mut Blur, &'a [f32], &'a [f32], &'a mut [f32]),
    }
    let items = crate::bands::Handoff::new(vec![
        Job::Plane(b0, plane, mu),
        Job::Product(b1, plane, plane, s11),
    ]);
    executor.run(items.len(), &|index| match items.take(index) {
        Some(Job::Plane(blur, input, output)) => {
            blur.blur_plane(input, output, width, height, executor);
        }
        Some(Job::Product(blur, a, b, output)) => {
            blur.blur_product_plane(a, b, output, width, height, executor);
        }
        None => {}
    });
}

/// Directly box-downscales interleaved 8-bit sRGB into scale-1 linear-RGB planes
/// without allocating full-resolution `f32` planes. Bit-identical to
/// `deinterleave_rgb_with` + `downscale_by_2`.
#[cfg(feature = "evaluator")]
#[allow(
    clippy::indexing_slicing,
    reason = "u8 index into [f32; 256] LUT is statically in bounds"
)]
pub(crate) fn downscale_srgb8_to_scale1(
    rgb: &[u8],
    lut: &[f32; 256],
    in_w: usize,
    in_h: usize,
    executor: &dyn BandExecutor,
) -> [Vec<f32>; 3] {
    let out_w = pyramid::half(in_w);
    let out_h = pyramid::half(in_h);
    let out_len = out_w.saturating_mul(out_h);
    let mut dst: [Vec<f32>; 3] = [
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
    ];
    if in_w == 0 || in_h == 0 {
        return dst;
    }
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let band_rows = BAND_ROWS;
    let band_len = out_w.saturating_mul(band_rows);
    let [r, g, b] = &mut dst;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut outs) = bands.take(index) else {
            return;
        };
        if outs.len() != 3 {
            return;
        }
        let bp = outs.pop().unwrap_or(&mut []);
        let gp = outs.pop().unwrap_or(&mut []);
        let rp = outs.pop().unwrap_or(&mut []);
        let oy0 = index.saturating_mul(band_rows);
        let rows = rp.len() / out_w.max(1);
        let row_bytes = in_w.saturating_mul(3);
        let full_pairs = in_w / 2;
        for local_y in 0..rows {
            let oy = oy0 + local_y;
            let y0 = (oy * 2).min(last_y);
            let y1 = (oy * 2 + 1).min(last_y);
            let r0_base = y0.saturating_mul(row_bytes);
            let r1_base = y1.saturating_mul(row_bytes);
            let out_base = local_y.saturating_mul(out_w);
            if let (Some(src0), Some(src1), Some(ro), Some(go), Some(bo)) = (
                rgb.get(r0_base..r0_base.saturating_add(full_pairs.saturating_mul(6))),
                rgb.get(r1_base..r1_base.saturating_add(full_pairs.saturating_mul(6))),
                rp.get_mut(out_base..out_base.saturating_add(full_pairs)),
                gp.get_mut(out_base..out_base.saturating_add(full_pairs)),
                bp.get_mut(out_base..out_base.saturating_add(full_pairs)),
            ) {
                for ((((p0, p1), r_slot), g_slot), b_slot) in src0
                    .chunks_exact(6)
                    .zip(src1.chunks_exact(6))
                    .zip(ro.iter_mut())
                    .zip(go.iter_mut())
                    .zip(bo.iter_mut())
                {
                    if let (&[r00, g00, b00, r01, g01, b01], &[r10, g10, b10, r11, g11, b11]) =
                        (p0, p1)
                    {
                        *r_slot = (lut[usize::from(r00)]
                            + lut[usize::from(r01)]
                            + lut[usize::from(r10)]
                            + lut[usize::from(r11)])
                            * 0.25;
                        *g_slot = (lut[usize::from(g00)]
                            + lut[usize::from(g01)]
                            + lut[usize::from(g10)]
                            + lut[usize::from(g11)])
                            * 0.25;
                        *b_slot = (lut[usize::from(b00)]
                            + lut[usize::from(b01)]
                            + lut[usize::from(b10)]
                            + lut[usize::from(b11)])
                            * 0.25;
                    }
                }
            }
            if full_pairs < out_w {
                let ox = full_pairs;
                let x0 = last_x.saturating_mul(3);
                let i00 = r0_base + x0;
                let i10 = r1_base + x0;
                let out_idx = out_base + ox;
                let sample = |base: usize, ch: usize| -> f32 {
                    rgb.get(base + ch).map_or(0.0, |&v| lut[usize::from(v)])
                };
                if let Some(slot) = rp.get_mut(out_idx) {
                    let s0 = sample(i00, 0);
                    let s1 = sample(i10, 0);
                    *slot = (s0 + s0 + s1 + s1) * 0.25;
                }
                if let Some(slot) = gp.get_mut(out_idx) {
                    let s0 = sample(i00, 1);
                    let s1 = sample(i10, 1);
                    *slot = (s0 + s0 + s1 + s1) * 0.25;
                }
                if let Some(slot) = bp.get_mut(out_idx) {
                    let s0 = sample(i00, 2);
                    let s1 = sample(i10, 2);
                    *slot = (s0 + s0 + s1 + s1) * 0.25;
                }
            }
        }
    });
    dst
}

/// Directly maps interleaved 8-bit sRGB pixels via `map_px` and box-downscales
/// into scale-1 linear-RGB planes in parallel without allocating a full-res
/// mapped RGB buffer. Bit-identical to materialising the mapped RGB frame and
/// calling [`downscale_srgb8_to_scale1`].
#[cfg(feature = "evaluator")]
#[allow(
    clippy::indexing_slicing,
    reason = "u8 index into [f32; 256] LUT is statically in bounds"
)]
pub(crate) fn downscale_mapped_srgb8_to_scale1(
    rgb: &[u8],
    lut: &[f32; 256],
    in_w: usize,
    in_h: usize,
    executor: &dyn BandExecutor,
    map_px: &(impl Fn([u8; 3]) -> [u8; 3] + Sync),
) -> [Vec<f32>; 3] {
    let out_w = pyramid::half(in_w);
    let out_h = pyramid::half(in_h);
    let out_len = out_w.saturating_mul(out_h);
    let mut dst: [Vec<f32>; 3] = [
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
    ];
    if in_w == 0 || in_h == 0 {
        return dst;
    }
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let band_rows = BAND_ROWS;
    let band_len = out_w.saturating_mul(band_rows);
    let [r, g, b] = &mut dst;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut outs) = bands.take(index) else {
            return;
        };
        if outs.len() != 3 {
            return;
        }
        let bp = outs.pop().unwrap_or(&mut []);
        let gp = outs.pop().unwrap_or(&mut []);
        let rp = outs.pop().unwrap_or(&mut []);
        let oy0 = index.saturating_mul(band_rows);
        let rows = rp.len() / out_w.max(1);
        let row_bytes = in_w.saturating_mul(3);
        let full_pairs = in_w / 2;
        for local_y in 0..rows {
            let oy = oy0 + local_y;
            let y0 = (oy * 2).min(last_y);
            let y1 = (oy * 2 + 1).min(last_y);
            let r0_base = y0.saturating_mul(row_bytes);
            let r1_base = y1.saturating_mul(row_bytes);
            let out_base = local_y.saturating_mul(out_w);
            if let (Some(src0), Some(src1), Some(ro), Some(go), Some(bo)) = (
                rgb.get(r0_base..r0_base.saturating_add(full_pairs.saturating_mul(6))),
                rgb.get(r1_base..r1_base.saturating_add(full_pairs.saturating_mul(6))),
                rp.get_mut(out_base..out_base.saturating_add(full_pairs)),
                gp.get_mut(out_base..out_base.saturating_add(full_pairs)),
                bp.get_mut(out_base..out_base.saturating_add(full_pairs)),
            ) {
                for ((((p0, p1), r_slot), g_slot), b_slot) in src0
                    .chunks_exact(6)
                    .zip(src1.chunks_exact(6))
                    .zip(ro.iter_mut())
                    .zip(go.iter_mut())
                    .zip(bo.iter_mut())
                {
                    if let (&[r00, g00, b00, r01, g01, b01], &[r10, g10, b10, r11, g11, b11]) =
                        (p0, p1)
                    {
                        let m00 = map_px([r00, g00, b00]);
                        let m01 = map_px([r01, g01, b01]);
                        let m10 = map_px([r10, g10, b10]);
                        let m11 = map_px([r11, g11, b11]);
                        *r_slot = (lut[usize::from(m00[0])]
                            + lut[usize::from(m01[0])]
                            + lut[usize::from(m10[0])]
                            + lut[usize::from(m11[0])])
                            * 0.25;
                        *g_slot = (lut[usize::from(m00[1])]
                            + lut[usize::from(m01[1])]
                            + lut[usize::from(m10[1])]
                            + lut[usize::from(m11[1])])
                            * 0.25;
                        *b_slot = (lut[usize::from(m00[2])]
                            + lut[usize::from(m01[2])]
                            + lut[usize::from(m10[2])]
                            + lut[usize::from(m11[2])])
                            * 0.25;
                    }
                }
            }
            if full_pairs < out_w {
                let ox = full_pairs;
                let x0 = last_x.saturating_mul(3);
                let i00 = r0_base + x0;
                let i10 = r1_base + x0;
                let out_idx = out_base + ox;
                let p0 = rgb
                    .get(i00..i00 + 3)
                    .map_or([0; 3], |s| map_px([s[0], s[1], s[2]]));
                let p1 = rgb
                    .get(i10..i10 + 3)
                    .map_or([0; 3], |s| map_px([s[0], s[1], s[2]]));
                if let Some(slot) = rp.get_mut(out_idx) {
                    let s0 = lut[usize::from(p0[0])];
                    let s1 = lut[usize::from(p1[0])];
                    *slot = (s0 + s0 + s1 + s1) * 0.25;
                }
                if let Some(slot) = gp.get_mut(out_idx) {
                    let s0 = lut[usize::from(p0[1])];
                    let s1 = lut[usize::from(p1[1])];
                    *slot = (s0 + s0 + s1 + s1) * 0.25;
                }
                if let Some(slot) = bp.get_mut(out_idx) {
                    let s0 = lut[usize::from(p0[2])];
                    let s1 = lut[usize::from(p1[2])];
                    *slot = (s0 + s0 + s1 + s1) * 0.25;
                }
            }
        }
    });
    dst
}

/// Directly box-downscales 8-bit grayscale sRGB into 3 identical scale-1
/// linear-RGB planes without allocating a 3-channel RGB8 copy.
#[cfg(feature = "evaluator")]
#[allow(
    clippy::indexing_slicing,
    reason = "u8 index into [f32; 256] LUT is statically in bounds"
)]
fn downscale_gray8_to_scale1(
    gray: &[u8],
    lut: &[f32; 256],
    in_w: usize,
    in_h: usize,
    executor: &dyn BandExecutor,
) -> [Vec<f32>; 3] {
    let out_w = pyramid::half(in_w);
    let out_h = pyramid::half(in_h);
    let out_len = out_w.saturating_mul(out_h);
    let mut dst: [Vec<f32>; 3] = [
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
    ];
    if in_w == 0 || in_h == 0 {
        return dst;
    }
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let band_rows = BAND_ROWS;
    let band_len = out_w.saturating_mul(band_rows);
    let [r, g, b] = &mut dst;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut outs) = bands.take(index) else {
            return;
        };
        if outs.len() != 3 {
            return;
        }
        let bp = outs.pop().unwrap_or(&mut []);
        let gp = outs.pop().unwrap_or(&mut []);
        let rp = outs.pop().unwrap_or(&mut []);
        let oy0 = index.saturating_mul(band_rows);
        let rows = rp.len() / out_w.max(1);
        let full_pairs = in_w / 2;
        for local_y in 0..rows {
            let oy = oy0 + local_y;
            let y0 = (oy * 2).min(last_y);
            let y1 = (oy * 2 + 1).min(last_y);
            let r0_base = y0.saturating_mul(in_w);
            let r1_base = y1.saturating_mul(in_w);
            let out_base = local_y.saturating_mul(out_w);
            if let (Some(src0), Some(src1), Some(ro), Some(go), Some(bo)) = (
                gray.get(r0_base..r0_base.saturating_add(full_pairs.saturating_mul(2))),
                gray.get(r1_base..r1_base.saturating_add(full_pairs.saturating_mul(2))),
                rp.get_mut(out_base..out_base.saturating_add(full_pairs)),
                gp.get_mut(out_base..out_base.saturating_add(full_pairs)),
                bp.get_mut(out_base..out_base.saturating_add(full_pairs)),
            ) {
                for ((((p0, p1), r_slot), g_slot), b_slot) in src0
                    .chunks_exact(2)
                    .zip(src1.chunks_exact(2))
                    .zip(ro.iter_mut())
                    .zip(go.iter_mut())
                    .zip(bo.iter_mut())
                {
                    if let (&[v00, v01], &[v10, v11]) = (p0, p1) {
                        let v = (lut[usize::from(v00)]
                            + lut[usize::from(v01)]
                            + lut[usize::from(v10)]
                            + lut[usize::from(v11)])
                            * 0.25;
                        *r_slot = v;
                        *g_slot = v;
                        *b_slot = v;
                    }
                }
            }
            if full_pairs < out_w {
                let out_idx = out_base + full_pairs;
                let s0 = gray
                    .get(r0_base + last_x)
                    .map_or(0.0, |&v| lut[usize::from(v)]);
                let s1 = gray
                    .get(r1_base + last_x)
                    .map_or(0.0, |&v| lut[usize::from(v)]);
                let v = (s0 + s0 + s1 + s1) * 0.25;
                if let Some(slot) = rp.get_mut(out_idx) {
                    *slot = v;
                }
                if let Some(slot) = gp.get_mut(out_idx) {
                    *slot = v;
                }
                if let Some(slot) = bp.get_mut(out_idx) {
                    *slot = v;
                }
            }
        }
    });
    dst
}

/// Directly box-downscales interleaved `1..=16`-bit sRGB into scale-1 linear-RGB
/// planes without allocating full-resolution `f32` planes.
#[cfg(feature = "evaluator")]
fn downscale_srgb16_to_scale1(
    rgb: &[u16],
    lut: &[f32],
    max: f32,
    in_w: usize,
    in_h: usize,
    executor: &dyn BandExecutor,
) -> [Vec<f32>; 3] {
    let out_w = pyramid::half(in_w);
    let out_h = pyramid::half(in_h);
    let out_len = out_w.saturating_mul(out_h);
    let mut dst: [Vec<f32>; 3] = [
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
    ];
    if in_w == 0 || in_h == 0 {
        return dst;
    }
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let band_rows = BAND_ROWS;
    let band_len = out_w.saturating_mul(band_rows);
    let [r, g, b] = &mut dst;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut outs) = bands.take(index) else {
            return;
        };
        if outs.len() != 3 {
            return;
        }
        let bp = outs.pop().unwrap_or(&mut []);
        let gp = outs.pop().unwrap_or(&mut []);
        let rp = outs.pop().unwrap_or(&mut []);
        let oy0 = index.saturating_mul(band_rows);
        let rows = rp.len() / out_w.max(1);
        for local_y in 0..rows {
            let oy = oy0 + local_y;
            let y0 = (oy * 2).min(last_y);
            let y1 = (oy * 2 + 1).min(last_y);
            let r0_base = y0.saturating_mul(in_w).saturating_mul(3);
            let r1_base = y1.saturating_mul(in_w).saturating_mul(3);
            let out_base = local_y.saturating_mul(out_w);
            for ox in 0..out_w {
                let x0 = (ox * 2).min(last_x).saturating_mul(3);
                let x1 = (ox * 2 + 1).min(last_x).saturating_mul(3);
                let i00 = r0_base + x0;
                let i01 = r0_base + x1;
                let i10 = r1_base + x0;
                let i11 = r1_base + x1;
                let out_idx = out_base + ox;
                let sample = |base: usize, ch: usize| -> f32 {
                    rgb.get(base + ch).map_or(0.0, |&v| {
                        lut.get(usize::from(v))
                            .copied()
                            .unwrap_or_else(|| jpxl_core::color::srgb_to_linear(f32::from(v) / max))
                    })
                };
                if let Some(slot) = rp.get_mut(out_idx) {
                    *slot =
                        (sample(i00, 0) + sample(i01, 0) + sample(i10, 0) + sample(i11, 0)) * 0.25;
                }
                if let Some(slot) = gp.get_mut(out_idx) {
                    *slot =
                        (sample(i00, 1) + sample(i01, 1) + sample(i10, 1) + sample(i11, 1)) * 0.25;
                }
                if let Some(slot) = bp.get_mut(out_idx) {
                    *slot =
                        (sample(i00, 2) + sample(i01, 2) + sample(i10, 2) + sample(i11, 2)) * 0.25;
                }
            }
        }
    });
    dst
}

/// Directly box-downscales interleaved 8-bit sRGBA (composited over the
/// deterministic 8x8 neutral checkerboard) into scale-1 linear-RGB planes.
#[cfg(feature = "evaluator")]
#[allow(
    clippy::indexing_slicing,
    reason = "u8 index into [f32; 256] LUT is statically in bounds"
)]
fn downscale_rgba8_to_scale1(
    rgba: &[u8],
    lut: &[f32; 256],
    premultiplied: bool,
    in_w: usize,
    in_h: usize,
    executor: &dyn BandExecutor,
) -> [Vec<f32>; 3] {
    let out_w = pyramid::half(in_w);
    let out_h = pyramid::half(in_h);
    let out_len = out_w.saturating_mul(out_h);
    let mut dst: [Vec<f32>; 3] = [
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
    ];
    if in_w == 0 || in_h == 0 {
        return dst;
    }
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let band_rows = BAND_ROWS;
    let band_len = out_w.saturating_mul(band_rows);
    let [r, g, b] = &mut dst;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut outs) = bands.take(index) else {
            return;
        };
        if outs.len() != 3 {
            return;
        }
        let bp = outs.pop().unwrap_or(&mut []);
        let gp = outs.pop().unwrap_or(&mut []);
        let rp = outs.pop().unwrap_or(&mut []);
        let oy0 = index.saturating_mul(band_rows);
        let rows = rp.len() / out_w.max(1);
        let comp_px = |x: usize, y: usize| -> [f32; 3] {
            let base = y.saturating_mul(in_w).saturating_add(x).saturating_mul(4);
            let Some(px) = rgba.get(base..base + 4) else {
                return [0.0; 3];
            };
            let cr = lut[usize::from(px[0])];
            let cg = lut[usize::from(px[1])];
            let cb = lut[usize::from(px[2])];
            let ca = px[3];
            if ca == 255 {
                return [cr, cg, cb];
            }
            let a = (f32::from(ca) / 255.0).clamp(0.0, 1.0);
            let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
                0.25f32
            } else {
                0.75f32
            };
            let oma = (1.0 - a) * bg;
            if premultiplied {
                [cr + oma, cg + oma, cb + oma]
            } else {
                [cr * a + oma, cg * a + oma, cb * a + oma]
            }
        };
        for local_y in 0..rows {
            let oy = oy0 + local_y;
            let y0 = (oy * 2).min(last_y);
            let y1 = (oy * 2 + 1).min(last_y);
            let out_base = local_y.saturating_mul(out_w);
            for ox in 0..out_w {
                let x0 = (ox * 2).min(last_x);
                let x1 = (ox * 2 + 1).min(last_x);
                let p00 = comp_px(x0, y0);
                let p01 = comp_px(x1, y0);
                let p10 = comp_px(x0, y1);
                let p11 = comp_px(x1, y1);
                let out_idx = out_base + ox;
                if let Some(slot) = rp.get_mut(out_idx) {
                    *slot = (p00[0] + p01[0] + p10[0] + p11[0]) * 0.25;
                }
                if let Some(slot) = gp.get_mut(out_idx) {
                    *slot = (p00[1] + p01[1] + p10[1] + p11[1]) * 0.25;
                }
                if let Some(slot) = bp.get_mut(out_idx) {
                    *slot = (p00[2] + p01[2] + p10[2] + p11[2]) * 0.25;
                }
            }
        }
    });
    dst
}

/// Directly box-downscales interleaved `1..=16`-bit sRGBA (composited over the
/// deterministic 8x8 neutral checkerboard) into scale-1 linear-RGB planes.
#[cfg(feature = "evaluator")]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors downscale_srgb16_to_scale1 plus premultiplied alpha flag"
)]
fn downscale_rgba16_to_scale1(
    rgba: &[u16],
    lut: &[f32],
    max: f32,
    premultiplied: bool,
    in_w: usize,
    in_h: usize,
    executor: &dyn BandExecutor,
) -> [Vec<f32>; 3] {
    let out_w = pyramid::half(in_w);
    let out_h = pyramid::half(in_h);
    let out_len = out_w.saturating_mul(out_h);
    let mut dst: [Vec<f32>; 3] = [
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
        vec![0.0f32; out_len],
    ];
    if in_w == 0 || in_h == 0 {
        return dst;
    }
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let band_rows = BAND_ROWS;
    let band_len = out_w.saturating_mul(band_rows);
    let [r, g, b] = &mut dst;
    let bands = mutable_bands(
        vec![r.as_mut_slice(), g.as_mut_slice(), b.as_mut_slice()],
        band_len,
    );
    executor.run(bands.len(), &|index| {
        let Some(mut outs) = bands.take(index) else {
            return;
        };
        if outs.len() != 3 {
            return;
        }
        let bp = outs.pop().unwrap_or(&mut []);
        let gp = outs.pop().unwrap_or(&mut []);
        let rp = outs.pop().unwrap_or(&mut []);
        let oy0 = index.saturating_mul(band_rows);
        let rows = rp.len() / out_w.max(1);
        let lookup = |v: u16| -> f32 {
            lut.get(usize::from(v))
                .copied()
                .unwrap_or_else(|| jpxl_core::color::srgb_to_linear(f32::from(v) / max))
        };
        let comp_px = |x: usize, y: usize| -> [f32; 3] {
            let base = y.saturating_mul(in_w).saturating_add(x).saturating_mul(4);
            let Some(px) = rgba.get(base..base + 4) else {
                return [0.0; 3];
            };
            let cr = lookup(px.first().copied().unwrap_or(0));
            let cg = lookup(px.get(1).copied().unwrap_or(0));
            let cb = lookup(px.get(2).copied().unwrap_or(0));
            let ca = px.get(3).copied().unwrap_or(u16::MAX);
            let a = (f32::from(ca) / max).clamp(0.0, 1.0);
            if a >= 1.0 {
                return [cr, cg, cb];
            }
            let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
                0.25f32
            } else {
                0.75f32
            };
            let oma = (1.0 - a) * bg;
            if premultiplied {
                [cr + oma, cg + oma, cb + oma]
            } else {
                [cr * a + oma, cg * a + oma, cb * a + oma]
            }
        };
        for local_y in 0..rows {
            let oy = oy0 + local_y;
            let y0 = (oy * 2).min(last_y);
            let y1 = (oy * 2 + 1).min(last_y);
            let out_base = local_y.saturating_mul(out_w);
            for ox in 0..out_w {
                let x0 = (ox * 2).min(last_x);
                let x1 = (ox * 2 + 1).min(last_x);
                let p00 = comp_px(x0, y0);
                let p01 = comp_px(x1, y0);
                let p10 = comp_px(x0, y1);
                let p11 = comp_px(x1, y1);
                let out_idx = out_base + ox;
                if let Some(slot) = rp.get_mut(out_idx) {
                    *slot = (p00[0] + p01[0] + p10[0] + p11[0]) * 0.25;
                }
                if let Some(slot) = gp.get_mut(out_idx) {
                    *slot = (p00[1] + p01[1] + p10[1] + p11[1]) * 0.25;
                }
                if let Some(slot) = bp.get_mut(out_idx) {
                    *slot = (p00[2] + p01[2] + p10[2] + p11[2]) * 0.25;
                }
            }
        }
    });
    dst
}
