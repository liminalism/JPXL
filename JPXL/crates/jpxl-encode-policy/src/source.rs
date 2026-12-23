//! `PreparedFrame`: the normalized encoder input (`Encoder-plan1.md` §2.1).
//!
//! This is the first of the two *search-input* IRs, and it lives on the policy
//! side because nothing in it reaches the wire. It is the source image after
//! colour conversion and nothing else.
//!
//! # Why the plane store is a type
//!
//! §2.1's point: a 50-megapixel three-channel `f32` XYB image is roughly
//! 600 MB before a single candidate transform. Full-frame residency has to be
//! a *choice*, not the only implementation. [`PlaneStore`] is therefore an
//! enum from day one, with [`PlaneStoreKind::TiledSpill`] deliberately absent
//! until milestone 10 — but with every accessor already shaped so adding it
//! does not change a caller.

use jpxl_core::color::linear_srgb_to_xyb_planes;

use crate::error::{PolicyError, Result};

/// One row band of a source image handed to a worker exactly once: the
/// interleaved sRGB bytes and the three disjoint plane slices they convert
/// into (see [`PreparedFrame::from_srgb8_with`]).
type SourceBand<'a> =
    std::sync::Mutex<Option<(&'a [u8], &'a mut [f32], &'a mut [f32], &'a mut [f32])>>;

/// [`SourceBand`] for a high-precision source (see
/// [`PreparedFrame::from_srgb16_with`]).
type WideSourceBand<'a> =
    std::sync::Mutex<Option<(&'a [u16], &'a mut [f32], &'a mut [f32], &'a mut [f32])>>;

/// How a plane store holds its samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneStoreKind {
    /// Every sample in RAM.
    Resident,
}

/// One channel's samples.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneStore {
    samples: Box<[f32]>,
}

impl PlaneStore {
    /// A resident store over `samples`.
    #[must_use]
    pub fn resident(samples: Vec<f32>) -> Self {
        Self {
            samples: samples.into_boxed_slice(),
        }
    }

    /// How the samples are held.
    #[must_use]
    pub const fn kind(&self) -> PlaneStoreKind {
        PlaneStoreKind::Resident
    }

    /// The samples in raster order.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The sample at `(x, y)` of a `stride`-wide plane, or `None` past the
    /// end.
    #[must_use]
    pub fn at(&self, x: u32, y: u32, stride: u32) -> Option<f32> {
        let index = u64::from(y) * u64::from(stride) + u64::from(x);
        usize::try_from(index)
            .ok()
            .and_then(|i| self.samples.get(i))
            .copied()
    }
}

/// The three XYB planes.
#[derive(Debug, Clone, PartialEq)]
pub struct XybPlanes {
    /// X.
    pub x: PlaneStore,
    /// Y.
    pub y: PlaneStore,
    /// B.
    pub b: PlaneStore,
}

/// The normalized encoder input.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedFrame {
    width: u32,
    height: u32,
    xyb: XybPlanes,
    intensity_target: f32,
    grayscale: bool,
    /// Whether the image header should declare `ColourSpace::kGrey` (18181-1 E.2)
    /// so decoders output a single greyscale channel rather than 3-channel RGB.
    greyscale_output: bool,
    /// Structure statistics attached at preparation by callers that read
    /// the 8-bit samples (see [`crate::preanalysis`]); `None` otherwise.
    preanalysis: Option<crate::preanalysis::PreanalysisFeatures>,
    /// Optional stored integer alpha plane and its §D.3.6 descriptor.
    extra_alpha: Option<(Vec<i32>, jpxl_encode::vardct::plan::ExtraChannelDecision)>,
    /// Pre-encoded extra-channel Modular sections invariant across VarDCT probes.
    extra_cache: Option<std::sync::Arc<jpxl_encode::vardct::PreEncodedExtraChannels>>,
    /// Declared full-resolution `(width, height)` when `upsampling > 1`.
    upsampled_size: Option<(u32, u32)>,
    /// §K.2 `frame_header.upsampling` (`1, 2, 4, 8`).
    upsampling: u32,
    /// §K.3 extracted patch dictionary and placements.
    patch_bundle: Option<(
        Vec<jpxl_core::patches::PatchReference>,
        Vec<jpxl_core::patches::PatchEntry>,
    )>,
    /// §K.4 extracted splines bundle.
    splines_bundle: jpxl_core::splines::SplinesBundle,
    /// §K.5 photon-noise synthesis parameters.
    noise_params: Option<jpxl_core::noise::NoiseParams>,
}

impl PreparedFrame {
    /// Converts linear sRGB planes to XYB and wraps them.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] for a zero dimension and
    /// [`PolicyError::SampleCountMismatch`] if a plane is not
    /// `width * height` long.
    pub fn from_linear_srgb(
        width: u32,
        height: u32,
        mut r: Vec<f32>,
        mut g: Vec<f32>,
        mut b: Vec<f32>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        let expected = u64::from(width) * u64::from(height);
        for plane in [&r, &g, &b] {
            let found = plane.len() as u64;
            if found != expected {
                return Err(PolicyError::SampleCountMismatch { expected, found });
            }
        }
        // Preserve this source-domain fact before the irreversible RGB -> XYB
        // conversion. Slice 15 uses it as a hard no-op gate: a true grayscale
        // input must retain the pre-CfL codestream byte for byte, rather than
        // relying on near-zero floating-point regression to rediscover that.
        let grayscale = r
            .iter()
            .zip(&g)
            .zip(&b)
            .all(|((&red, &green), &blue)| red == green && green == blue);
        let preanalysis = if usize::try_from(width).unwrap_or(0) >= crate::preanalysis::CELL
            && usize::try_from(height).unwrap_or(0) >= crate::preanalysis::CELL
        {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "linear_to_srgb is clamped to [0, 255] before narrowing to u8"
            )]
            let to_u8 =
                |v: f32| (jpxl_core::color::linear_to_srgb(v).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            crate::preanalysis::preanalysis_features(width, height, |i| {
                [
                    to_u8(r.get(i).copied().unwrap_or(0.0)),
                    to_u8(g.get(i).copied().unwrap_or(0.0)),
                    to_u8(b.get(i).copied().unwrap_or(0.0)),
                ]
            })
        } else {
            None
        };
        linear_srgb_to_xyb_planes(&mut r, &mut g, &mut b);
        Ok(Self {
            width,
            height,
            xyb: XybPlanes {
                x: PlaneStore::resident(r),
                y: PlaneStore::resident(g),
                b: PlaneStore::resident(b),
            },
            intensity_target: jpxl_core::color::NOMINAL_INTENSITY_TARGET,
            grayscale,
            greyscale_output: false,
            preanalysis,
            extra_alpha: None,
            extra_cache: None,
            upsampled_size: None,
            upsampling: 1,
            patch_bundle: None,
            splines_bundle: jpxl_core::splines::SplinesBundle::default(),
            noise_params: None,
        })
    }

    /// Wraps already-converted XYB planes (for example after inverse-Gaborish
    /// preconditioning).
    ///
    /// `grayscale` is a source-domain fact and must be preserved from the
    /// original RGB conversion — inverse Gaborish does not invent chroma.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] for a zero dimension and
    /// [`PolicyError::SampleCountMismatch`] if a plane is not
    /// `width * height` long.
    pub fn from_xyb(
        width: u32,
        height: u32,
        x: Vec<f32>,
        y: Vec<f32>,
        b: Vec<f32>,
        grayscale: bool,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        let expected = u64::from(width) * u64::from(height);
        for plane in [&x, &y, &b] {
            let found = plane.len() as u64;
            if found != expected {
                return Err(PolicyError::SampleCountMismatch { expected, found });
            }
        }
        Ok(Self {
            width,
            height,
            xyb: XybPlanes {
                x: PlaneStore::resident(x),
                y: PlaneStore::resident(y),
                b: PlaneStore::resident(b),
            },
            intensity_target: jpxl_core::color::NOMINAL_INTENSITY_TARGET,
            grayscale,
            greyscale_output: false,
            preanalysis: None,
            extra_alpha: None,
            extra_cache: None,
            upsampled_size: None,
            upsampling: 1,
            patch_bundle: None,
            splines_bundle: jpxl_core::splines::SplinesBundle::default(),
            noise_params: None,
        })
    }

    /// Converts an 8-bit sRGB image, interleaved RGB, to XYB.
    ///
    /// The two stages a decoder runs in reverse: the IEC 61966-2-1 EOTF turns
    /// each code point into linear light, and L.2's forward opsin transform
    /// turns linear light into XYB. `intensity_target` stays nominal, so
    /// L.2.2's `itscale` is exactly 1 and the decoder's inverse is the exact
    /// inverse of this.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] for a zero dimension and
    /// [`PolicyError::SampleCountMismatch`] if `rgb` is not
    /// `width * height * 3` long.
    pub fn from_srgb8(width: u32, height: u32, rgb: &[u8]) -> Result<Self> {
        Self::from_srgb8_with(width, height, rgb, None)
    }

    /// [`Self::from_srgb8`], spreading the conversion over `executor`'s
    /// workers when one is given (Phase 38).
    ///
    /// The image is cut into bands of whole rows; each band deinterleaves,
    /// linearises and converts its own pixels into disjoint slices of the
    /// three planes, and the grayscale flag is the conjunction of the bands'
    /// flags. Every operation is per pixel, so the planes are bit-identical
    /// to the serial conversion whatever the band size or worker count.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb8`].
    pub fn from_srgb8_with(
        width: u32,
        height: u32,
        rgb: &[u8],
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Result<Self> {
        Self::from_srgb8_with_preanalysis(width, height, rgb, executor, true)
    }

    /// [`Self::from_srgb8_with`], allowing callers that never read
    /// [`Self::preanalysis`] (such as target-rate and fixed-quantizer paths)
    /// to skip the 32×32 preanalysis pass cleanly.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb8_with`].
    pub fn from_srgb8_with_preanalysis(
        width: u32,
        height: u32,
        rgb: &[u8],
        executor: Option<&jpxl_encode::EncodeExecutor>,
        compute_preanalysis: bool,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        let expected = u64::from(width) * u64::from(height) * 3;
        let found = rgb.len() as u64;
        if found != expected {
            return Err(PolicyError::SampleCountMismatch { expected, found });
        }
        let pixels = rgb.len() / 3;
        // Phase 29: an 8-bit sample has only 256 distinct values, so the
        // `powf`-based transfer curve is evaluated once per byte value here
        // instead of once per sample. `profile-guided`: a fresh perf/inferno
        // profile on this session's host found `<f32>::powf` (inside
        // `srgb_to_linear`) among the top self-time leaves, entirely from
        // this per-pixel call site. The lookup returns bit-identical values
        // to calling `srgb_to_linear` directly, since it is the same
        // function evaluated on the same exact float for each byte.
        let lut: [f32; 256] =
            core::array::from_fn(|byte| jpxl_core::color::srgb_to_linear(byte as f32 / 255.0));

        // One band's work: deinterleave through the LUT, note whether every
        // pixel is grey, then convert the band's rows to XYB in place.
        let convert_band = |src: &[u8], r: &mut [f32], g: &mut [f32], b: &mut [f32]| -> bool {
            let mut grayscale = true;
            for (((px, rs), gs), bs) in src
                .chunks_exact(3)
                .zip(r.iter_mut())
                .zip(g.iter_mut())
                .zip(b.iter_mut())
            {
                let (cr, cg, cb) = (
                    px.first().copied().unwrap_or(0),
                    px.get(1).copied().unwrap_or(0),
                    px.get(2).copied().unwrap_or(0),
                );
                grayscale &= cr == cg && cg == cb;
                *rs = lut.get(usize::from(cr)).copied().unwrap_or(0.0);
                *gs = lut.get(usize::from(cg)).copied().unwrap_or(0.0);
                *bs = lut.get(usize::from(cb)).copied().unwrap_or(0.0);
            }
            linear_srgb_to_xyb_planes(r, g, b);
            grayscale
        };

        let mut r = vec![0.0f32; pixels];
        let mut g = vec![0.0f32; pixels];
        let mut b = vec![0.0f32; pixels];
        let grayscale = match executor {
            Some(executor) if pixels > 0 => {
                // Whole-row bands of about 64 rows: enough items to fill the
                // workers on a small frame, large enough to amortise dispatch.
                let row = usize::try_from(width).unwrap_or(usize::MAX);
                let band_len = row.saturating_mul(64).max(1);
                let bands: Vec<SourceBand<'_>> = rgb
                    .chunks(band_len * 3)
                    .zip(r.chunks_mut(band_len))
                    .zip(g.chunks_mut(band_len))
                    .zip(b.chunks_mut(band_len))
                    .map(|(((src, rs), gs), bs)| std::sync::Mutex::new(Some((src, rs, gs, bs))))
                    .collect();
                let flags = executor.map_ordered(bands.len(), |index| {
                    let (src, rs, gs, bs) = bands
                        .get(index)
                        .ok_or(PolicyError::Unsupported {
                            what: "a source band index outside the frame",
                        })?
                        .lock()
                        .map_err(|_| PolicyError::Unsupported {
                            what: "a poisoned source band",
                        })?
                        .take()
                        .ok_or(PolicyError::Unsupported {
                            what: "a source band converted twice",
                        })?;
                    Ok::<bool, PolicyError>(convert_band(src, rs, gs, bs))
                })?;
                flags.iter().all(|&flag| flag)
            }
            _ => convert_band(rgb, &mut r, &mut g, &mut b),
        };
        let preanalysis = if compute_preanalysis {
            match executor {
                Some(exec) => crate::preanalysis_srgb8_with(width, height, rgb, exec),
                None => crate::preanalysis_srgb8(width, height, rgb),
            }
        } else {
            None
        };
        Ok(Self::from_xyb_planes(width, height, r, g, b, grayscale)?.with_preanalysis(preanalysis))
    }

    /// Converts a high-precision sRGB image, interleaved RGB, to XYB.
    ///
    /// The same two stages as [`Self::from_srgb8`] — the IEC 61966-2-1 EOTF to
    /// linear light, then L.2's forward opsin transform — but reading samples
    /// that carry more than eight bits each. `bits_per_sample` is the source's
    /// own depth in `1..=16`; each sample is normalised by `2^bits - 1`, so a
    /// 10-, 12-, 14- or 16-bit original keeps every code point it arrived with
    /// instead of being rounded to 256 levels first.
    ///
    /// # Why this is not `from_srgb8` with wider inputs
    ///
    /// [`Self::from_srgb8`] evaluates the transfer curve through a 256-entry
    /// lookup table, which is exact there because an 8-bit sample has exactly
    /// 256 distinct values. That table cannot represent a 16-bit sample, and
    /// quantizing to it would throw away the precision this constructor exists
    /// to keep — so the curve is evaluated per sample here. The result is the
    /// same function, at the source's own resolution.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] for a zero dimension or a
    /// `bits_per_sample` outside `1..=16`, and
    /// [`PolicyError::SampleCountMismatch`] if `rgb` is not
    /// `width * height * 3` long.
    pub fn from_srgb16(width: u32, height: u32, rgb: &[u16], bits_per_sample: u32) -> Result<Self> {
        Self::from_srgb16_with(width, height, rgb, bits_per_sample, None)
    }

    /// [`Self::from_srgb16`], spreading the conversion over `executor`'s
    /// workers when one is given.
    ///
    /// As with [`Self::from_srgb8_with`], every operation is per pixel, so the
    /// planes are bit-identical to the serial conversion whatever the band
    /// size or worker count.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb16`].
    pub fn from_srgb16_with(
        width: u32,
        height: u32,
        rgb: &[u16],
        bits_per_sample: u32,
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Result<Self> {
        Self::from_srgb16_with_preanalysis(width, height, rgb, bits_per_sample, executor, true)
    }

    /// [`Self::from_srgb16_with`], allowing callers that never read
    /// [`Self::preanalysis`] to skip the 32×32 preanalysis pass.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb16_with`].
    pub fn from_srgb16_with_preanalysis(
        width: u32,
        height: u32,
        rgb: &[u16],
        bits_per_sample: u32,
        executor: Option<&jpxl_encode::EncodeExecutor>,
        compute_preanalysis: bool,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        if bits_per_sample == 0 || bits_per_sample > 16 {
            return Err(PolicyError::Unsupported {
                what: "a source bit depth outside 1..=16",
            });
        }
        let expected = u64::from(width) * u64::from(height) * 3;
        let found = rgb.len() as u64;
        if found != expected {
            return Err(PolicyError::SampleCountMismatch { expected, found });
        }
        let pixels = rgb.len() / 3;
        // `2^bits - 1` is the source's white point: a 16-bit sample is full
        // scale at 65535, a 12-bit one at 4095. Normalising by anything else
        // would shift the whole tone curve.
        //
        // This *divides* rather than multiplying by a precomputed reciprocal.
        // `1.0 / 255.0` is not exactly representable, so `s * (1.0 / 255.0)`
        // and `s / 255.0` disagree in the last bit for some samples — and that
        // is enough to move a quantized coefficient and change the emitted
        // bytes. Dividing keeps this path bit-identical to the 8-bit LUT in
        // `from_srgb8_with`, which is what `the_wide_entry_point_agrees_with_
        // the_8_bit_one_on_8_bit_input` pins.
        let max = f32::from(u16::MAX).min(((1u32 << bits_per_sample) - 1) as f32);
        let divisor = if max > 0.0 { max } else { 1.0 };

        // Reuse process-wide cached 65,536-entry LUT for 16-bit sRGB; build
        // a small depth-exact table only for `bits_per_sample < 16`.
        let owned_lut: Vec<f32>;
        let lut: &[f32] = if bits_per_sample == 16 {
            jpxl_core::color::srgb16_to_linear_lut()
        } else {
            let lut_len = 1usize << bits_per_sample;
            owned_lut = (0..lut_len)
                .map(|v| jpxl_core::color::srgb_to_linear(v as f32 / divisor))
                .collect();
            &owned_lut
        };
        let lookup = |s: u16| -> f32 {
            lut.get(usize::from(s))
                .copied()
                .unwrap_or_else(|| jpxl_core::color::srgb_to_linear(f32::from(s) / divisor))
        };

        let convert_band = |src: &[u16], r: &mut [f32], g: &mut [f32], b: &mut [f32]| -> bool {
            let mut grayscale = true;
            for (((px, rs), gs), bs) in src
                .chunks_exact(3)
                .zip(r.iter_mut())
                .zip(g.iter_mut())
                .zip(b.iter_mut())
            {
                let (cr, cg, cb) = (
                    px.first().copied().unwrap_or(0),
                    px.get(1).copied().unwrap_or(0),
                    px.get(2).copied().unwrap_or(0),
                );
                grayscale &= cr == cg && cg == cb;
                *rs = lookup(cr);
                *gs = lookup(cg);
                *bs = lookup(cb);
            }
            linear_srgb_to_xyb_planes(r, g, b);
            grayscale
        };

        let mut r = vec![0.0f32; pixels];
        let mut g = vec![0.0f32; pixels];
        let mut b = vec![0.0f32; pixels];
        let grayscale = match executor {
            Some(executor) if pixels > 0 => {
                let row = usize::try_from(width).unwrap_or(usize::MAX);
                let band_len = row.saturating_mul(64).max(1);
                let bands: Vec<WideSourceBand<'_>> = rgb
                    .chunks(band_len * 3)
                    .zip(r.chunks_mut(band_len))
                    .zip(g.chunks_mut(band_len))
                    .zip(b.chunks_mut(band_len))
                    .map(|(((src, rs), gs), bs)| std::sync::Mutex::new(Some((src, rs, gs, bs))))
                    .collect();
                let flags = executor.map_ordered(bands.len(), |index| {
                    let (src, rs, gs, bs) = bands
                        .get(index)
                        .ok_or(PolicyError::Unsupported {
                            what: "a source band index outside the frame",
                        })?
                        .lock()
                        .map_err(|_| PolicyError::Unsupported {
                            what: "a poisoned source band",
                        })?
                        .take()
                        .ok_or(PolicyError::Unsupported {
                            what: "a source band converted twice",
                        })?;
                    Ok::<bool, PolicyError>(convert_band(src, rs, gs, bs))
                })?;
                flags.iter().all(|&flag| flag)
            }
            _ => convert_band(rgb, &mut r, &mut g, &mut b),
        };
        let preanalysis = if compute_preanalysis {
            match executor {
                Some(exec) => {
                    crate::preanalysis_srgb16_with(width, height, rgb, bits_per_sample, exec)
                }
                None => crate::preanalysis_srgb16(width, height, rgb, bits_per_sample),
            }
        } else {
            None
        };
        Ok(Self::from_xyb_planes(width, height, r, g, b, grayscale)?.with_preanalysis(preanalysis))
    }

    /// Wraps freshly converted XYB planes with a source-domain grayscale flag.
    fn from_xyb_planes(
        width: u32,
        height: u32,
        x: Vec<f32>,
        y: Vec<f32>,
        b: Vec<f32>,
        grayscale: bool,
    ) -> Result<Self> {
        let expected = u64::from(width) * u64::from(height);
        for plane in [&x, &y, &b] {
            let found = plane.len() as u64;
            if found != expected {
                return Err(PolicyError::SampleCountMismatch { expected, found });
            }
        }
        Ok(Self {
            width,
            height,
            xyb: XybPlanes {
                x: PlaneStore::resident(x),
                y: PlaneStore::resident(y),
                b: PlaneStore::resident(b),
            },
            intensity_target: jpxl_core::color::NOMINAL_INTENSITY_TARGET,
            grayscale,
            greyscale_output: false,
            preanalysis: None,
            extra_alpha: None,
            extra_cache: None,
            upsampled_size: None,
            upsampling: 1,
            patch_bundle: None,
            splines_bundle: jpxl_core::splines::SplinesBundle::default(),
            noise_params: None,
        })
    }

    /// Frame width in samples.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in samples.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The XYB planes.
    #[must_use]
    pub const fn xyb(&self) -> &XybPlanes {
        &self.xyb
    }

    /// The intensity target the analysis stage weights against.
    #[must_use]
    pub const fn intensity_target(&self) -> f32 {
        self.intensity_target
    }

    /// Whether the source RGB planes were exactly identical before conversion
    /// to XYB.
    ///
    /// This is deliberately a source-domain property. Testing XYB after the
    /// opsin transform would make the grayscale gate depend on floating-point
    /// cancellation and could turn a byte-identical no-op into a searched CfL
    /// stream on another target.
    #[must_use]
    pub const fn is_grayscale(&self) -> bool {
        self.grayscale
    }

    /// The structure statistics attached at preparation, if any.
    #[must_use]
    pub const fn preanalysis(&self) -> Option<crate::preanalysis::PreanalysisFeatures> {
        self.preanalysis
    }

    /// Attaches the source-domain structure statistics (computed by the
    /// caller from the samples the frame was prepared from). They inform
    /// the quality controller's first guess only; no plan reads them.
    #[must_use]
    pub const fn with_preanalysis(
        mut self,
        features: Option<crate::preanalysis::PreanalysisFeatures>,
    ) -> Self {
        self.preanalysis = features;
        self
    }

    /// Replaces the three XYB planes with new samples of identical dimensions,
    /// preserving `grayscale`, `preanalysis`, and all Annex K / alpha extensions.
    pub fn replace_xyb(&self, x: Vec<f32>, y: Vec<f32>, b: Vec<f32>) -> Result<Self> {
        let expected = u64::from(self.width) * u64::from(self.height);
        for plane in [&x, &y, &b] {
            let found = plane.len() as u64;
            if found != expected {
                return Err(PolicyError::SampleCountMismatch { expected, found });
            }
        }
        Ok(Self {
            width: self.width,
            height: self.height,
            xyb: XybPlanes {
                x: PlaneStore::resident(x),
                y: PlaneStore::resident(y),
                b: PlaneStore::resident(b),
            },
            intensity_target: self.intensity_target,
            grayscale: self.grayscale,
            greyscale_output: self.greyscale_output,
            preanalysis: self.preanalysis,
            extra_alpha: self.extra_alpha.clone(),
            extra_cache: self.extra_cache.clone(),
            upsampled_size: self.upsampled_size,
            upsampling: self.upsampling,
            patch_bundle: self.patch_bundle.clone(),
            splines_bundle: self.splines_bundle.clone(),
            noise_params: self.noise_params,
        })
    }

    /// Preconditions each XYB plane in place for decoder Gaborish (default J.1
    /// weights), replacing one plane at a time so the original plane is dropped
    /// immediately instead of retaining both source and preconditioned frames
    /// across the search.
    pub(crate) fn precondition_gaborish_in_place_with(
        &mut self,
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) {
        let width = usize::try_from(self.width).unwrap_or(0);
        let height = usize::try_from(self.height).unwrap_or(0);
        let k = jpxl_encode::vardct::gaborish::GaborKernel::default_j1();
        let y = jpxl_encode::vardct::gaborish::gaborish_precondition_plane_with(
            self.xyb.y.samples(),
            width,
            height,
            k,
            executor,
        );
        self.xyb.y = PlaneStore::resident(y);
        let x = jpxl_encode::vardct::gaborish::gaborish_precondition_plane_with(
            self.xyb.x.samples(),
            width,
            height,
            k,
            executor,
        );
        self.xyb.x = PlaneStore::resident(x);
        let b = jpxl_encode::vardct::gaborish::gaborish_precondition_plane_with(
            self.xyb.b.samples(),
            width,
            height,
            k,
            executor,
        );
        self.xyb.b = PlaneStore::resident(b);
    }

    /// Converts interleaved 8-bit sRGBA samples to XYB plus a stored integer alpha plane.
    pub fn from_rgba8(width: u32, height: u32, rgba: &[u8], premultiplied: bool) -> Result<Self> {
        Self::from_rgba8_with(width, height, rgba, premultiplied, None)
    }

    /// [`Self::from_rgba8`], spreading colour conversion over `executor`.
    pub fn from_rgba8_with(
        width: u32,
        height: u32,
        rgba: &[u8],
        premultiplied: bool,
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        let expected = u64::from(width) * u64::from(height) * 4;
        let found = rgba.len() as u64;
        if found != expected {
            return Err(PolicyError::SampleCountMismatch { expected, found });
        }
        let pixels = rgba.len() / 4;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha = Vec::with_capacity(pixels);
        for px in rgba.chunks_exact(4) {
            rgb.push(px.first().copied().unwrap_or(0));
            rgb.push(px.get(1).copied().unwrap_or(0));
            rgb.push(px.get(2).copied().unwrap_or(0));
            alpha.push(i32::from(px.get(3).copied().unwrap_or(255)));
        }
        if !premultiplied {
            silence_invisible_rgb8(width, height, &mut rgb, &alpha);
        }
        let mut frame = Self::from_srgb8_with(width, height, &rgb, executor)?;
        frame.extra_alpha = Some((
            alpha,
            jpxl_encode::vardct::plan::ExtraChannelDecision {
                bits_per_sample: 8,
                alpha_associated: premultiplied,
            },
        ));
        Ok(frame)
    }

    /// Converts interleaved `1..=16`-bit sRGBA samples to XYB plus a stored integer alpha plane.
    pub fn from_rgba16(
        width: u32,
        height: u32,
        rgba: &[u16],
        bits_per_sample: u32,
        premultiplied: bool,
    ) -> Result<Self> {
        Self::from_rgba16_with(width, height, rgba, bits_per_sample, premultiplied, None)
    }

    /// [`Self::from_rgba16`], spreading colour conversion over `executor`.
    pub fn from_rgba16_with(
        width: u32,
        height: u32,
        rgba: &[u16],
        bits_per_sample: u32,
        premultiplied: bool,
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        if bits_per_sample == 0 || bits_per_sample > 16 {
            return Err(PolicyError::Unsupported {
                what: "a source bit depth outside 1..=16",
            });
        }
        let expected = u64::from(width) * u64::from(height) * 4;
        let found = rgba.len() as u64;
        if found != expected {
            return Err(PolicyError::SampleCountMismatch { expected, found });
        }
        let max_val = i32::try_from((1u32 << bits_per_sample) - 1).unwrap_or(65_535);
        let pixels = rgba.len() / 4;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha = Vec::with_capacity(pixels);
        for px in rgba.chunks_exact(4) {
            rgb.push(px.first().copied().unwrap_or(0));
            rgb.push(px.get(1).copied().unwrap_or(0));
            rgb.push(px.get(2).copied().unwrap_or(0));
            alpha.push(i32::from(px.get(3).copied().unwrap_or(0)).clamp(0, max_val));
        }
        if !premultiplied {
            silence_invisible_rgb16(width, height, &mut rgb, &alpha);
        }
        let mut frame = Self::from_srgb16_with(width, height, &rgb, bits_per_sample, executor)?;
        frame.extra_alpha = Some((
            alpha,
            jpxl_encode::vardct::plan::ExtraChannelDecision {
                bits_per_sample,
                alpha_associated: premultiplied,
            },
        ));
        Ok(frame)
    }

    /// Box-downsamples this frame by `factor` (`2, 4, 8`) for §K.2 `upsampling`.
    pub fn downsample_for_upsampling(&self, factor: u32) -> Result<Self> {
        if !matches!(factor, 1 | 2 | 4 | 8) {
            return Err(PolicyError::Unsupported {
                what: "upsampling factor outside {1, 2, 4, 8}",
            });
        }
        if factor == 1 {
            return Ok(self.clone());
        }
        let (full_w, full_h) = self.upsampled_size.unwrap_or((self.width, self.height));
        let (stored_w, stored_h, dx) = jpxl_core::upsampling::downsample_plane_box(
            self.xyb.x.samples(),
            self.width,
            self.height,
            factor,
        );
        let (_, _, dy) = jpxl_core::upsampling::downsample_plane_box(
            self.xyb.y.samples(),
            self.width,
            self.height,
            factor,
        );
        let (_, _, db) = jpxl_core::upsampling::downsample_plane_box(
            self.xyb.b.samples(),
            self.width,
            self.height,
            factor,
        );

        let ds_alpha = self.extra_alpha.as_ref().map(|(alpha, ec)| {
            let mut out = vec![0i32; (stored_w as usize) * (stored_h as usize)];
            let k = factor as usize;
            let sw = self.width as usize;
            let sh = self.height as usize;
            let dw = stored_w as usize;
            for oy in 0..(stored_h as usize) {
                for ox in 0..(stored_w as usize) {
                    let mut sum = 0i64;
                    for ry in 0..k {
                        let sy = (oy * k + ry).min(sh.saturating_sub(1));
                        for rx in 0..k {
                            let sx = (ox * k + rx).min(sw.saturating_sub(1));
                            sum += i64::from(alpha.get(sy * sw + sx).copied().unwrap_or(0));
                        }
                    }
                    let denom = (k * k) as i64;
                    if let Some(slot) = out.get_mut(oy * dw + ox) {
                        *slot = i32::try_from((sum + denom / 2) / denom).unwrap_or(0);
                    }
                }
            }
            (out, *ec)
        });

        Ok(Self {
            width: stored_w,
            height: stored_h,
            xyb: XybPlanes {
                x: PlaneStore::resident(dx),
                y: PlaneStore::resident(dy),
                b: PlaneStore::resident(db),
            },
            intensity_target: self.intensity_target,
            grayscale: self.grayscale,
            greyscale_output: self.greyscale_output,
            preanalysis: None,
            extra_alpha: ds_alpha,
            extra_cache: None,
            upsampled_size: Some((full_w, full_h)),
            upsampling: factor,
            patch_bundle: self.patch_bundle.clone(),
            splines_bundle: self.splines_bundle.clone(),
            noise_params: None,
        })
    }

    /// Attaches §K.3 patch references and placements to this frame.
    #[must_use]
    pub fn with_patches(
        mut self,
        refs: Vec<jpxl_core::patches::PatchReference>,
        patches: Vec<jpxl_core::patches::PatchEntry>,
    ) -> Self {
        self.patch_bundle = Some((refs, patches));
        self
    }

    /// Attaches a §K.4 splines bundle to this frame.
    #[must_use]
    pub fn with_splines(mut self, splines: jpxl_core::splines::SplinesBundle) -> Self {
        self.splines_bundle = splines;
        self
    }

    /// Attaches §K.5 photon-noise synthesis parameters to this frame.
    #[must_use]
    pub const fn with_noise(mut self, noise: Option<jpxl_core::noise::NoiseParams>) -> Self {
        self.noise_params = noise;
        self
    }

    /// Stored integer alpha plane and §D.3.6 descriptor, if RGBA.
    #[must_use]
    pub fn extra_alpha(&self) -> Option<(&[i32], jpxl_encode::vardct::plan::ExtraChannelDecision)> {
        self.extra_alpha.as_ref().map(|(p, ec)| (p.as_slice(), *ec))
    }

    /// Cached pre-encoded extra-channel Modular bit-slices, if built.
    #[must_use]
    pub fn extra_cache(
        &self,
    ) -> Option<&std::sync::Arc<jpxl_encode::vardct::PreEncodedExtraChannels>> {
        self.extra_cache.as_ref()
    }

    /// Pre-encodes lossless extra-channel Modular sections once so VarDCT
    /// rate/quality probes reuse them at `O(1)` bit-count cost.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::Encode`] if extra-channel encoding fails.
    pub fn preencode_extra_alpha(
        &mut self,
        executor: &jpxl_encode::EncodeExecutor,
    ) -> Result<Option<u64>> {
        if let Some(cache) = &self.extra_cache {
            return Ok(Some(cache.total_bytes()));
        }
        let Some((alpha, _)) = &self.extra_alpha else {
            return Ok(None);
        };
        let geometry = jpxl_encode::vardct::VardctGeometry::new(
            self.width,
            self.height,
            jpxl_encode::vardct::headers::VARDCT_GROUP_SIZE_SHIFT,
            1,
        )
        .map_err(PolicyError::Plan)?;
        let cache = jpxl_encode::vardct::preencode_extra_channels(
            &geometry,
            std::slice::from_ref(alpha),
            executor,
        )?;
        let bytes = cache.total_bytes();
        self.extra_cache = Some(std::sync::Arc::new(cache));
        Ok(Some(bytes))
    }

    /// Prepares extra-channel alpha for a `--bpp` / byte-target VarDCT encode:
    ///
    /// 1. Pre-encodes upgraded lossless alpha (constant tile / GCD / `Gradient`
    ///    / `Weighted` + `fast_lz77`) once into `self.extra_cache`.
    /// 2. Keeps alpha **100% lossless** whenever it fits within `60%` of
    ///    `target_bytes`.
    /// 3. Only when lossless alpha exceeds `0.60 * target_bytes`, walks exact
    ///    divisors `m | ((1 << bits) - 1)` with closed-loop lattice-preserving
    ///    quantization (exact `0` and `max_val` endpoints, zero DPCM drift under
    ///    `Predictor::Gradient` + `multiplier = m`) until alpha fits within
    ///    `50%` of `target_bytes` (or reaches binary cutout `m = max_val`).
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::Encode`] / [`PolicyError::Plan`] on invalid geometry.
    pub fn prepare_alpha_for_rate_target(
        &mut self,
        target_bytes: u64,
        executor: &jpxl_encode::EncodeExecutor,
    ) -> Result<Option<u64>> {
        let Some(lossless_bytes) = self.preencode_extra_alpha(executor)? else {
            return Ok(None);
        };
        let trigger_bytes = target_bytes.saturating_mul(60) / 100;
        if lossless_bytes <= trigger_bytes {
            return Ok(Some(lossless_bytes));
        }
        let Some((ref orig_alpha, ec)) = self.extra_alpha else {
            return Ok(Some(lossless_bytes));
        };
        let bits = ec.bits_per_sample.clamp(1, 16);
        let max_val = i32::try_from((1u32 << bits) - 1).unwrap_or(65_535);
        if max_val <= 1 {
            return Ok(Some(lossless_bytes));
        }
        let geometry = jpxl_encode::vardct::VardctGeometry::new(
            self.width,
            self.height,
            jpxl_encode::vardct::headers::VARDCT_GROUP_SIZE_SHIFT,
            1,
        )
        .map_err(PolicyError::Plan)?;
        let goal_bytes = target_bytes.saturating_mul(50) / 100;
        let divisors = exact_divisors_ascending(max_val as u32);
        let mut best_alpha: Option<Vec<i32>> = None;
        let mut best_cache: Option<jpxl_encode::vardct::PreEncodedExtraChannels> = None;
        let mut best_bytes = lossless_bytes;
        for step in divisors {
            if step <= 1 {
                continue;
            }
            let step_i32 = i32::try_from(step).unwrap_or(max_val);
            let quantized = quantize_alpha_closed_loop(orig_alpha, max_val, step_i32);
            let cache = jpxl_encode::vardct::preencode_extra_channels(
                &geometry,
                std::slice::from_ref(&quantized),
                executor,
            )?;
            let bytes = cache.total_bytes();
            if bytes < best_bytes {
                best_bytes = bytes;
                best_alpha = Some(quantized);
                best_cache = Some(cache);
            }
            if best_bytes <= goal_bytes {
                break;
            }
        }
        if let (Some(q_alpha), Some(q_cache)) = (best_alpha, best_cache) {
            self.extra_alpha = Some((q_alpha, ec));
            self.extra_cache = Some(std::sync::Arc::new(q_cache));
        }
        Ok(Some(best_bytes))
    }

    /// Declared full-resolution dimensions when `upsampling > 1`.
    #[must_use]
    pub const fn upsampled_size(&self) -> Option<(u32, u32)> {
        self.upsampled_size
    }

    /// §K.2 upsampling factor (`1, 2, 4, 8`).
    #[must_use]
    pub const fn upsampling(&self) -> u32 {
        self.upsampling
    }

    /// Attached §K.3 patch references and entries, if any.
    #[must_use]
    pub fn patch_bundle(
        &self,
    ) -> Option<(
        &[jpxl_core::patches::PatchReference],
        &[jpxl_core::patches::PatchEntry],
    )> {
        self.patch_bundle
            .as_ref()
            .map(|(r, p)| (r.as_slice(), p.as_slice()))
    }

    /// Attached §K.4 splines bundle.
    #[must_use]
    pub const fn splines_bundle(&self) -> &jpxl_core::splines::SplinesBundle {
        &self.splines_bundle
    }

    /// Attached §K.5 noise LUT, if any.
    #[must_use]
    pub const fn noise_params(&self) -> Option<jpxl_core::noise::NoiseParams> {
        self.noise_params
    }

    /// Whether the source was explicitly greyscale and should emit `ColourSpace::kGrey`.
    #[must_use]
    pub const fn is_greyscale_output(&self) -> bool {
        self.greyscale_output
    }

    /// Converts 8-bit sRGB greyscale samples to XYB and marks the frame for
    /// `ColourSpace::kGrey` output.
    pub fn from_gray8(width: u32, height: u32, gray: &[u8]) -> Result<Self> {
        Self::from_gray8_with(width, height, gray, None)
    }

    /// [`Self::from_gray8`], spreading colour conversion over `executor`.
    pub fn from_gray8_with(
        width: u32,
        height: u32,
        gray: &[u8],
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        let expected = u64::from(width) * u64::from(height);
        let found = gray.len() as u64;
        if found != expected {
            return Err(PolicyError::SampleCountMismatch { expected, found });
        }
        let mut rgb = Vec::with_capacity(gray.len().saturating_mul(3));
        for &g in gray {
            rgb.extend_from_slice(&[g, g, g]);
        }
        let mut frame = Self::from_srgb8_with(width, height, &rgb, executor)?;
        frame.greyscale_output = true;
        Ok(frame)
    }

    /// Converts `1..=16`-bit sRGB greyscale samples to XYB and marks the frame
    /// for `ColourSpace::kGrey` output.
    pub fn from_gray16(
        width: u32,
        height: u32,
        gray: &[u16],
        bits_per_sample: u32,
    ) -> Result<Self> {
        Self::from_gray16_with(width, height, gray, bits_per_sample, None)
    }

    /// [`Self::from_gray16`], spreading colour conversion over `executor`.
    pub fn from_gray16_with(
        width: u32,
        height: u32,
        gray: &[u16],
        bits_per_sample: u32,
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero frame dimension",
            });
        }
        if bits_per_sample == 0 || bits_per_sample > 16 {
            return Err(PolicyError::Unsupported {
                what: "a source bit depth outside 1..=16",
            });
        }
        let expected = u64::from(width) * u64::from(height);
        let found = gray.len() as u64;
        if found != expected {
            return Err(PolicyError::SampleCountMismatch { expected, found });
        }
        let mut rgb = Vec::with_capacity(gray.len().saturating_mul(3));
        for &g in gray {
            rgb.extend_from_slice(&[g, g, g]);
        }
        let mut frame = Self::from_srgb16_with(width, height, &rgb, bits_per_sample, executor)?;
        frame.greyscale_output = true;
        Ok(frame)
    }

    /// Whether any Annex K / extra-channel / colour-space extension is active on this frame.
    #[must_use]
    pub fn has_extensions(&self) -> bool {
        self.upsampling > 1
            || self.upsampled_size.is_some()
            || self.extra_alpha.is_some()
            || self.patch_bundle.is_some()
            || !self.splines_bundle.is_empty()
            || self.noise_params.is_some()
            || self.greyscale_output
    }
}

/// Silences/smooths invisible RGB pixels where `alpha == 0` on non-premultiplied
/// 8-bit RGBA inputs so lossy VarDCT never wastes bits encoding invisible
/// transparent-region garbage or ringing across alpha edges.
///
/// Leaves all `alpha > 0` pixels bit-for-bit untouched.
#[allow(
    clippy::indexing_slicing,
    reason = "bounds checked at entry: n == w * h, alpha.len() >= n, rgb.len() >= 3 * n, dist.len() == n"
)]
fn silence_invisible_rgb8(width: u32, height: u32, rgb: &mut [u8], alpha: &[i32]) {
    let w = width as usize;
    let h = height as usize;
    let n = w.saturating_mul(h);
    if n == 0 || alpha.len() < n || rgb.len() < n.saturating_mul(3) {
        return;
    }
    let mut any_zero = false;
    let mut any_visible = false;
    for &a in alpha.iter().take(n) {
        if a <= 0 {
            any_zero = true;
        } else {
            any_visible = true;
        }
        if any_zero && any_visible {
            break;
        }
    }
    if !any_zero {
        return;
    }
    if !any_visible {
        rgb.fill(0);
        return;
    }
    const INF: u32 = u32::MAX / 2;
    let mut dist = vec![INF; n];
    for i in 0..n {
        if alpha[i] > 0 {
            dist[i] = 0;
        }
    }
    // Pass 1: top-left -> bottom-right nearest-visible Manhattan bleed.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let mut best = dist[i];
            if best == 0 {
                continue;
            }
            let mut src = i;
            if x > 0 && dist[i - 1] + 1 < best {
                best = dist[i - 1] + 1;
                src = i - 1;
            }
            if y > 0 && dist[i - w] + 1 < best {
                best = dist[i - w] + 1;
                src = i - w;
            }
            if src != i {
                dist[i] = best;
                let s3 = src * 3;
                let d3 = i * 3;
                rgb[d3] = rgb[s3];
                rgb[d3 + 1] = rgb[s3 + 1];
                rgb[d3 + 2] = rgb[s3 + 2];
            }
        }
    }
    // Pass 2: bottom-right -> top-left nearest-visible Manhattan bleed.
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let i = row + x;
            let mut best = dist[i];
            if best == 0 {
                continue;
            }
            let mut src = i;
            if x + 1 < w && dist[i + 1] + 1 < best {
                best = dist[i + 1] + 1;
                src = i + 1;
            }
            if y + 1 < h && dist[i + w] + 1 < best {
                best = dist[i + w] + 1;
                src = i + w;
            }
            if src != i {
                dist[i] = best;
                let s3 = src * 3;
                let d3 = i * 3;
                rgb[d3] = rgb[s3];
                rgb[d3 + 1] = rgb[s3 + 1];
                rgb[d3 + 2] = rgb[s3 + 2];
            }
        }
    }
    // Two 3x3 smoothing passes updating ONLY `alpha == 0` pixels to soften
    // interior Voronoi ridges without touching any visible pixel.
    let mut scratch = rgb.to_vec();
    for _ in 0..2 {
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                if alpha[i] > 0 {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let p = (nrow + nx) * 3;
                        sr += u32::from(rgb[p]);
                        sg += u32::from(rgb[p + 1]);
                        sb += u32::from(rgb[p + 2]);
                        cnt += 1;
                    }
                }
                let d3 = i * 3;
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "average of u8 values fits in u8"
                )]
                {
                    scratch[d3] = ((sr + cnt / 2) / cnt) as u8;
                    scratch[d3 + 1] = ((sg + cnt / 2) / cnt) as u8;
                    scratch[d3 + 2] = ((sb + cnt / 2) / cnt) as u8;
                }
            }
        }
        rgb.copy_from_slice(&scratch);
    }
}

/// 16-bit counterpart to [`silence_invisible_rgb8`].
#[allow(
    clippy::indexing_slicing,
    reason = "bounds checked at entry: n == w * h, alpha.len() >= n, rgb.len() >= 3 * n, dist.len() == n"
)]
fn silence_invisible_rgb16(width: u32, height: u32, rgb: &mut [u16], alpha: &[i32]) {
    let w = width as usize;
    let h = height as usize;
    let n = w.saturating_mul(h);
    if n == 0 || alpha.len() < n || rgb.len() < n.saturating_mul(3) {
        return;
    }
    let mut any_zero = false;
    let mut any_visible = false;
    for &a in alpha.iter().take(n) {
        if a <= 0 {
            any_zero = true;
        } else {
            any_visible = true;
        }
        if any_zero && any_visible {
            break;
        }
    }
    if !any_zero {
        return;
    }
    if !any_visible {
        rgb.fill(0);
        return;
    }
    const INF: u32 = u32::MAX / 2;
    let mut dist = vec![INF; n];
    for i in 0..n {
        if alpha[i] > 0 {
            dist[i] = 0;
        }
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let mut best = dist[i];
            if best == 0 {
                continue;
            }
            let mut src = i;
            if x > 0 && dist[i - 1] + 1 < best {
                best = dist[i - 1] + 1;
                src = i - 1;
            }
            if y > 0 && dist[i - w] + 1 < best {
                best = dist[i - w] + 1;
                src = i - w;
            }
            if src != i {
                dist[i] = best;
                let s3 = src * 3;
                let d3 = i * 3;
                rgb[d3] = rgb[s3];
                rgb[d3 + 1] = rgb[s3 + 1];
                rgb[d3 + 2] = rgb[s3 + 2];
            }
        }
    }
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let i = row + x;
            let mut best = dist[i];
            if best == 0 {
                continue;
            }
            let mut src = i;
            if x + 1 < w && dist[i + 1] + 1 < best {
                best = dist[i + 1] + 1;
                src = i + 1;
            }
            if y + 1 < h && dist[i + w] + 1 < best {
                best = dist[i + w] + 1;
                src = i + w;
            }
            if src != i {
                dist[i] = best;
                let s3 = src * 3;
                let d3 = i * 3;
                rgb[d3] = rgb[s3];
                rgb[d3 + 1] = rgb[s3 + 1];
                rgb[d3 + 2] = rgb[s3 + 2];
            }
        }
    }
    let mut scratch = rgb.to_vec();
    for _ in 0..2 {
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                if alpha[i] > 0 {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let p = (nrow + nx) * 3;
                        sr += u32::from(rgb[p]);
                        sg += u32::from(rgb[p + 1]);
                        sb += u32::from(rgb[p + 2]);
                        cnt += 1;
                    }
                }
                let d3 = i * 3;
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "average of u16 values fits in u16"
                )]
                {
                    scratch[d3] = ((sr + cnt / 2) / cnt) as u16;
                    scratch[d3 + 1] = ((sg + cnt / 2) / cnt) as u16;
                    scratch[d3 + 2] = ((sb + cnt / 2) / cnt) as u16;
                }
            }
        }
        rgb.copy_from_slice(&scratch);
    }
}

/// All exact positive divisors of `n` in ascending order.
fn exact_divisors_ascending(n: u32) -> Vec<u32> {
    if n == 0 {
        return Vec::new();
    }
    let mut small = Vec::new();
    let mut large = Vec::new();
    let mut d = 1u32;
    while d.saturating_mul(d) <= n {
        if n.is_multiple_of(d) {
            small.push(d);
            let q = n / d;
            if q != d {
                large.push(q);
            }
        }
        d += 1;
    }
    large.reverse();
    small.extend(large);
    small
}

/// Snaps `alpha` samples onto the exact-divisor lattice `step * k` (`step | max_val`)
/// preserving exact `0` and `max_val` endpoints. Because `Predictor::Gradient`
/// preserves lattice multiples, encoding the snapped plane with `offset = 0,
/// multiplier = step` is exact closed-loop DPCM with zero drift.
fn quantize_alpha_closed_loop(alpha: &[i32], max_val: i32, step: i32) -> Vec<i32> {
    let half = step / 2;
    alpha
        .iter()
        .map(|&s| {
            if s <= 0 {
                0
            } else if s >= max_val {
                max_val
            } else {
                (((s + half) / step) * step).clamp(0, max_val)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prepared_frame_holds_three_converted_planes() {
        let frame = PreparedFrame::from_linear_srgb(2, 2, vec![0.5; 4], vec![0.5; 4], vec![0.5; 4])
            .expect("legal frame");
        assert_eq!((frame.width(), frame.height()), (2, 2));
        assert_eq!(frame.xyb().y.samples().len(), 4);
        assert_eq!(frame.xyb().x.kind(), PlaneStoreKind::Resident);
        // Neutral grey has (near) zero X.
        let x = frame.xyb().x.at(0, 0, 2).expect("in range");
        assert!(x.abs() < 1e-3, "grey should decorrelate to X ~= 0, got {x}");
        assert!(frame.is_grayscale());
    }

    #[test]
    fn a_short_plane_is_rejected() {
        assert!(matches!(
            PreparedFrame::from_linear_srgb(2, 2, vec![0.0; 3], vec![0.0; 4], vec![0.0; 4]),
            Err(PolicyError::SampleCountMismatch { .. })
        ));
        assert!(matches!(
            PreparedFrame::from_linear_srgb(0, 2, Vec::new(), Vec::new(), Vec::new()),
            Err(PolicyError::Unsupported { .. })
        ));
    }
}
