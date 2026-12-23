//! The policy layer's [`PerceptualEvaluator`], implemented over the plan
//! renderer and the in-tree metric.
//!
//! The policy crate sees only the trait; this type is what the facade injects.
//! It keeps the precomputed source reference and the renderer/metric scratch
//! for the whole search, so each probe pays for one reconstruction and one
//! candidate-side metric pass.
//!
//! Scores are taken on the image a viewer would see: the rendered frame is
//! quantized to the frame's bit depth and re-linearised exactly as the
//! decoded file would be, so the in-loop score and `jpxl compare` on the
//! emitted stream agree.

use jpxl_encode::EncodeExecutor;
use jpxl_encode::vardct::ValidatedPixelPlan;
use jpxl_encode_policy::request::PerceptualMetric;
use jpxl_encode_policy::{PerceptualEvaluator, PerceptualObservation, PolicyError};
use jpxl_plan_render::PlanRenderer;

use crate::hybrid::HybridPerceptual;
use crate::reference::LOW_MEMORY_PIXELS;
use crate::ringing::ReferenceMask;
use crate::{
    HYBRID_METRIC_VERSION, LinearRgbView, METRIC_VERSION, MetricError, PrecomputedReference,
    ReferenceRetention, Ssimulacra2, cumulative_partial_errors,
};

/// Why an evaluator could not be built.
#[derive(Debug)]
pub enum EvaluatorError {
    /// The source cannot be scored (too small, or inconsistent planes).
    Metric(MetricError),
    /// The renderer's defaults could not be built.
    Render(jpxl_plan_render::RenderError),
}

impl core::fmt::Display for EvaluatorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Metric(e) => write!(f, "metric: {e}"),
            Self::Render(e) => write!(f, "render: {e}"),
        }
    }
}

impl std::error::Error for EvaluatorError {}

impl From<MetricError> for EvaluatorError {
    fn from(e: MetricError) -> Self {
        Self::Metric(e)
    }
}

impl From<jpxl_plan_render::RenderError> for EvaluatorError {
    fn from(e: jpxl_plan_render::RenderError) -> Self {
        Self::Render(e)
    }
}

/// Renders each candidate plan and scores it against a precomputed source.
pub struct PlanRenderEvaluator<'e> {
    renderer: PlanRenderer,
    metric_kind: PerceptualMetric,
    metric: Ssimulacra2,
    hybrid: Option<(HybridPerceptual, ReferenceMask)>,
    reference: PrecomputedReference,
    /// The candidate's linear-RGB planes, reused across probes so each probe
    /// reuses one set of planes rather than allocating three.
    linear: [Vec<f32>; 3],
    /// Optional normalized `[0, 1]` alpha plane and `premultiplied` flag for RGBA
    /// checkerboard compositing before scoring.
    alpha_linear: Option<(Vec<f32>, bool)>,
    bits_per_sample: u32,
    executor: &'e EncodeExecutor,
    evaluations: u32,
    low_memory: bool,
    /// Phase S1 shadow instrumentation: when set (`JPXL_SURROGATE_SHADOW`),
    /// every canonical evaluation also computes the half-resolution surrogate
    /// score of the same rendered planes and reports it alongside. Purely
    /// observational — the canonical score is computed and returned unchanged.
    surrogate_shadow: bool,
    /// Certified early-rejection shadow (`JPXL_REJECTION_SHADOW`): every
    /// canonical evaluation also reports the cumulative weighted error after
    /// each completed metric scale, from which an exact upper bound on the
    /// final score can be derived offline. Purely observational.
    rejection_shadow: bool,
}

impl<'e> PlanRenderEvaluator<'e> {
    /// Builds the evaluator from interleaved 8-bit sRGB.
    ///
    /// # Errors
    ///
    /// [`EvaluatorError::Metric`] for a frame below the metric's 8x8 floor
    /// or a sample count that does not match the dimensions.
    pub fn from_srgb8(
        width: u32,
        height: u32,
        rgb: &[u8],
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        if u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS {
            return Self::from_srgb8_arc(width, height, std::sync::Arc::from(rgb), executor);
        }
        let lut: [f32; 256] =
            core::array::from_fn(|v| jpxl_core::color::srgb_to_linear(v as f32 / 255.0));
        let planes = deinterleave_rgb_with(width, rgb, executor, |v| {
            lut.get(usize::from(v)).copied().unwrap_or(0.0)
        });
        Self::from_linear_planes(width, height, planes, 8, executor)
    }

    /// Builds the evaluator from a shared 8-bit sRGB buffer, avoiding an extra
    /// copy on large frames where the reference retains only scales 1..5 in
    /// `f32` and streams scale 0 directly from `rgb`.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb8`].
    pub fn from_srgb8_arc(
        width: u32,
        height: u32,
        rgb: std::sync::Arc<[u8]>,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        if u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS {
            let reference = PrecomputedReference::from_srgb8_compact(width, height, rgb, executor)?;
            return Self::from_precomputed_reference(width, height, reference, 8, executor);
        }
        Self::from_srgb8(width, height, &rgb, executor)
    }

    /// Builds the evaluator directly from 8-bit grayscale sRGB (`1 B/px`),
    /// avoiding a `3x` RGB expansion copy.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb8`].
    pub fn from_gray8(
        width: u32,
        height: u32,
        gray: &[u8],
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        if u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS {
            let reference = PrecomputedReference::from_gray8_compact(
                width,
                height,
                std::sync::Arc::from(gray),
                executor,
            )?;
            return Self::from_precomputed_reference(width, height, reference, 8, executor);
        }
        let lut: [f32; 256] =
            core::array::from_fn(|v| jpxl_core::color::srgb_to_linear(v as f32 / 255.0));
        let plane: Vec<f32> = gray
            .iter()
            .map(|&v| lut.get(usize::from(v)).copied().unwrap_or(0.0))
            .collect();
        let planes = [plane.clone(), plane.clone(), plane];
        Self::from_linear_planes(width, height, planes, 8, executor)
    }

    /// Builds the evaluator from interleaved high-precision sRGB samples of
    /// `bits_per_sample` bits each.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb8`].
    pub fn from_srgb16(
        width: u32,
        height: u32,
        rgb: &[u16],
        bits_per_sample: u32,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        if u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS {
            return Self::from_srgb16_arc(
                width,
                height,
                std::sync::Arc::from(rgb),
                bits_per_sample,
                executor,
            );
        }
        let clamped_bits = bits_per_sample.clamp(1, 16);
        let max = f32::from(u16::MAX).min(((1u32 << clamped_bits) - 1) as f32);
        let owned_lut: Vec<f32>;
        let lut: &[f32] = if clamped_bits == 16 {
            jpxl_core::color::srgb16_to_linear_lut()
        } else {
            owned_lut = (0..(1usize << clamped_bits))
                .map(|v| jpxl_core::color::srgb_to_linear(v as f32 / max))
                .collect();
            &owned_lut
        };
        let planes = deinterleave_rgb_with(width, rgb, executor, |v| {
            lut.get(usize::from(v))
                .copied()
                .unwrap_or_else(|| jpxl_core::color::srgb_to_linear(f32::from(v) / max))
        });
        Self::from_linear_planes(width, height, planes, bits_per_sample, executor)
    }

    /// Builds the evaluator from a shared high-precision sRGB buffer.
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb16`].
    pub fn from_srgb16_arc(
        width: u32,
        height: u32,
        rgb: std::sync::Arc<[u16]>,
        bits_per_sample: u32,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        if u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS {
            let reference = PrecomputedReference::from_srgb16_compact(
                width,
                height,
                rgb,
                bits_per_sample,
                executor,
            )?;
            return Self::from_precomputed_reference(
                width,
                height,
                reference,
                bits_per_sample,
                executor,
            );
        }
        Self::from_srgb16(width, height, &rgb, bits_per_sample, executor)
    }

    /// Builds the evaluator from planar 32-bit linear-light sRGB samples
    /// (`TransferFunction::Linear`, binary32 `BitDepth` — no integer sRGB
    /// quantization step).
    ///
    /// # Errors
    ///
    /// As [`Self::from_srgb8`].
    pub fn from_linear_f32(
        width: u32,
        height: u32,
        planes: [Vec<f32>; 3],
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        Self::from_linear_planes(width, height, planes, 32, executor)
    }

    /// Builds the evaluator from interleaved 8-bit sRGBA samples, compositing
    /// both the source reference and rendered candidates over a deterministic
    /// neutral dual-tone checkerboard in linear light.
    pub fn from_rgba8(
        width: u32,
        height: u32,
        rgba: &[u8],
        premultiplied: bool,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels >= LOW_MEMORY_PIXELS {
            let arc: std::sync::Arc<[u8]> = std::sync::Arc::from(rgba);
            let reference = PrecomputedReference::from_rgba8_compact(
                width,
                height,
                std::sync::Arc::clone(&arc),
                premultiplied,
                executor,
            )?;
            let alpha: Vec<f32> = rgba
                .chunks_exact(4)
                .map(|px| f32::from(px.get(3).copied().unwrap_or(255)) / 255.0)
                .collect();
            let mut eval = Self::from_precomputed_reference(width, height, reference, 8, executor)?;
            eval.alpha_linear = Some((alpha, premultiplied));
            return Ok(eval);
        }
        let lut = jpxl_core::color::srgb8_to_linear_lut();
        let (planes, alpha) = deinterleave_rgba_checkerboard_with(
            width,
            rgba,
            premultiplied,
            executor,
            |v| lut.get(usize::from(v)).copied().unwrap_or(0.0),
            |a| f32::from(a) / 255.0,
        );
        let mut eval = Self::from_linear_planes(width, height, planes, 8, executor)?;
        eval.alpha_linear = Some((alpha, premultiplied));
        Ok(eval)
    }

    /// Builds the evaluator from interleaved `1..=16`-bit sRGBA samples.
    pub fn from_rgba16(
        width: u32,
        height: u32,
        rgba: &[u16],
        bits_per_sample: u32,
        premultiplied: bool,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        let clamped_bits = bits_per_sample.clamp(1, 16);
        let max = f32::from(u16::MAX).min(((1u32 << clamped_bits) - 1) as f32);
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels >= LOW_MEMORY_PIXELS {
            let arc: std::sync::Arc<[u16]> = std::sync::Arc::from(rgba);
            let reference = PrecomputedReference::from_rgba16_compact(
                width,
                height,
                std::sync::Arc::clone(&arc),
                bits_per_sample,
                premultiplied,
                executor,
            )?;
            let alpha: Vec<f32> = rgba
                .chunks_exact(4)
                .map(|px| (f32::from(px.get(3).copied().unwrap_or(u16::MAX)) / max).clamp(0.0, 1.0))
                .collect();
            let mut eval = Self::from_precomputed_reference(
                width,
                height,
                reference,
                bits_per_sample,
                executor,
            )?;
            eval.alpha_linear = Some((alpha, premultiplied));
            return Ok(eval);
        }
        let owned_lut: Vec<f32>;
        let lut: &[f32] = if clamped_bits == 16 {
            jpxl_core::color::srgb16_to_linear_lut()
        } else {
            owned_lut = (0..(1usize << clamped_bits))
                .map(|v| jpxl_core::color::srgb_to_linear(v as f32 / max))
                .collect();
            &owned_lut
        };
        let (planes, alpha) = deinterleave_rgba_checkerboard_with(
            width,
            rgba,
            premultiplied,
            executor,
            |v| {
                lut.get(usize::from(v))
                    .copied()
                    .unwrap_or_else(|| jpxl_core::color::srgb_to_linear(f32::from(v) / max))
            },
            |a| (f32::from(a) / max).clamp(0.0, 1.0),
        );
        let mut eval = Self::from_linear_planes(width, height, planes, bits_per_sample, executor)?;
        eval.alpha_linear = Some((alpha, premultiplied));
        Ok(eval)
    }

    /// Selects which perceptual metric (`Ssimulacra2` default or `Hybrid`)
    /// evaluates candidate plans.
    #[must_use]
    pub fn with_metric(mut self, kind: PerceptualMetric) -> Self {
        self.metric_kind = kind;
        if kind == PerceptualMetric::Hybrid && self.hybrid.is_none() {
            self.reference.ensure_scale0_planes(self.executor);
            let mask = ReferenceMask::new(&self.reference, self.executor);
            self.hybrid = Some((HybridPerceptual::new(), mask));
        }
        self
    }

    fn from_linear_planes(
        width: u32,
        height: u32,
        planes: [Vec<f32>; 3],
        bits_per_sample: u32,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        let reference = PrecomputedReference::new_owned(
            width,
            height,
            planes,
            ReferenceRetention::default_for(width, height),
            executor,
        )?;
        Self::from_precomputed_reference(width, height, reference, bits_per_sample, executor)
    }

    fn from_precomputed_reference(
        width: u32,
        height: u32,
        reference: PrecomputedReference,
        bits_per_sample: u32,
        executor: &'e EncodeExecutor,
    ) -> Result<Self, EvaluatorError> {
        Ok(Self {
            renderer: PlanRenderer::new()?,
            metric_kind: PerceptualMetric::Ssimulacra2,
            metric: Ssimulacra2::new(),
            hybrid: None,
            reference,
            linear: [Vec::new(), Vec::new(), Vec::new()],
            alpha_linear: None,
            bits_per_sample,
            executor,
            evaluations: 0,
            low_memory: u64::from(width).saturating_mul(u64::from(height)) >= LOW_MEMORY_PIXELS,
            surrogate_shadow: std::env::var_os("JPXL_SURROGATE_SHADOW")
                .is_some_and(|v| v != "0" && !v.is_empty()),
            rejection_shadow: std::env::var_os("JPXL_REJECTION_SHADOW")
                .is_some_and(|v| v != "0" && !v.is_empty()),
        })
    }

    /// The surrogate score of `candidate` through the Phase S3 decimating
    /// render — the varblocks' 2:1 box average reconstructed directly in the
    /// coefficient domain, restoration and colour at half resolution — with
    /// its wall time (render and metric together), when `want` asks for one
    /// (navigation pairing or the `JPXL_SURROGATE_SHADOW` instrumentation).
    fn surrogate_of(
        &mut self,
        want: bool,
        candidate: &ValidatedPixelPlan,
    ) -> (Option<f64>, Option<u64>) {
        if !want || candidate.plan().extensions.is_some() || self.alpha_linear.is_some() {
            return (None, None);
        }
        let start = std::time::Instant::now();
        let Ok((width, height, half)) = self.renderer.render_linear_at_depth_decimated_with(
            candidate,
            self.bits_per_sample,
            self.executor,
        ) else {
            return (None, None);
        };
        let score = {
            let [r, g, b] = &half;
            let Ok(view) = LinearRgbView::new(width, height, r, g, b) else {
                return (None, None);
            };
            self.metric
                .score_surrogate_prescaled(&self.reference, view, self.executor)
                .ok()
                .map(|result| result.score)
        };
        // The half planes usually carry full-resolution capacity (they came
        // from a recycled canonical probe); hand them back so a canonical
        // render that follows resizes in place instead of allocating three
        // fresh planes.
        self.renderer.recycle_planes(half);
        let millis = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        (score, score.map(|_| millis))
    }

    /// Scores an arbitrary interleaved 8-bit sRGB frame against the retained
    /// source reference with the canonical metric.
    ///
    /// The routed text/UI candidate competition uses this to price its
    /// colour-reduced rasters: the pixels are linearised exactly as
    /// [`Self::from_srgb8`] linearised the source, so the score is the one
    /// `jpxl compare` would report between the decoded lossless stream of
    /// this raster and the original.
    ///
    /// # Errors
    ///
    /// [`MetricError`] if the dimensions do not match the reference.
    pub fn score_srgb8_candidate(
        &mut self,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<f64, MetricError> {
        let lut = jpxl_core::color::srgb8_to_linear_lut();
        if self.low_memory && self.hybrid.is_none() {
            if width != self.reference.width() || height != self.reference.height() {
                return Err(MetricError::DimensionMismatch {
                    reference: (self.reference.width(), self.reference.height()),
                    candidate: (width, height),
                });
            }
            let w = usize::try_from(width).unwrap_or(usize::MAX);
            let h = usize::try_from(height).unwrap_or(usize::MAX);
            let expected = w.saturating_mul(h).saturating_mul(3);
            if rgb.len() != expected {
                return Err(MetricError::PlaneLength {
                    expected: u64::from(width).saturating_mul(u64::from(height)),
                    found: (rgb.len() / 3) as u64,
                });
            }
            let executor = self.executor;
            let (s0_terms, scale1_rgb) =
                self.metric
                    .score_streamed_srgb8_scale0(&self.reference, rgb, lut, executor)?;
            let result =
                self.metric
                    .finish_from_scale1(&self.reference, s0_terms, scale1_rgb, executor)?;
            self.metric.release_scratch();
            self.evaluations = self.evaluations.saturating_add(1);
            return Ok(result.score);
        }
        let planes = deinterleave_rgb_with(width, rgb, self.executor, |v| {
            lut.get(usize::from(v)).copied().unwrap_or(0.0)
        });
        let [r, g, b] = &planes;
        let view = LinearRgbView::new(width, height, r, g, b)?;
        let score = if let Some((hybrid_scorer, mask)) = &mut self.hybrid {
            hybrid_scorer
                .score(&self.reference, mask, view, self.executor)?
                .score
        } else {
            self.metric
                .score(&self.reference, view, self.executor)?
                .score
        };
        self.evaluations = self.evaluations.saturating_add(1);
        Ok(score)
    }

    /// Boolean-only canonical SSIMULACRA2 check (`score >= floor`) with
    /// certified Scale-0 partial-error early rejection.
    ///
    /// Returns `Ok(Some(exact_score))` when the candidate meets `floor`, or
    /// `Ok(None)` as soon as Scale-0's partial non-negative error (divided by
    /// fixed full-frame `W * H`) proves the full-pyramid score cannot reach
    /// `floor` (or after full evaluation if `score < floor`).
    ///
    /// # Errors
    ///
    /// [`MetricError`] if dimensions or buffer length do not match.
    pub fn score_srgb8_candidate_at_least(
        &mut self,
        width: u32,
        height: u32,
        rgb: &[u8],
        floor: f64,
    ) -> Result<Option<f64>, MetricError> {
        let lut = jpxl_core::color::srgb8_to_linear_lut();
        if self.low_memory && self.hybrid.is_none() && floor > 0.0 {
            if width != self.reference.width() || height != self.reference.height() {
                return Err(MetricError::DimensionMismatch {
                    reference: (self.reference.width(), self.reference.height()),
                    candidate: (width, height),
                });
            }
            let w = usize::try_from(width).unwrap_or(usize::MAX);
            let h = usize::try_from(height).unwrap_or(usize::MAX);
            let expected = w.saturating_mul(h).saturating_mul(3);
            if rgb.len() != expected {
                return Err(MetricError::PlaneLength {
                    expected: u64::from(width).saturating_mul(u64::from(height)),
                    found: (rgb.len() / 3) as u64,
                });
            }
            let executor = self.executor;
            let Some((s0_terms, scale1_rgb)) = self.metric.score_streamed_srgb8_scale0_with_floor(
                &self.reference,
                rgb,
                lut,
                Some(floor),
                executor,
            )?
            else {
                self.metric.release_scratch();
                self.evaluations = self.evaluations.saturating_add(1);
                return Ok(None);
            };
            let result =
                self.metric
                    .finish_from_scale1(&self.reference, s0_terms, scale1_rgb, executor)?;
            self.metric.release_scratch();
            self.evaluations = self.evaluations.saturating_add(1);
            return Ok((result.score >= floor).then_some(result.score));
        }
        let score = self.score_srgb8_candidate(width, height, rgb)?;
        Ok((score >= floor).then_some(score))
    }

    /// Fast half-resolution surrogate SSIMULACRA2 score of an 8-bit sRGB
    /// candidate raster (`~4x` faster than [`Self::score_srgb8_candidate`]).
    /// Used only to propose a palette rung; the caller must still canonically
    /// verify the chosen rung via [`Self::score_srgb8_candidate`].
    ///
    /// # Errors
    ///
    /// [`MetricError`] if dimensions do not match or the frame is too small for
    /// a half-resolution scale.
    pub fn score_srgb8_surrogate(
        &mut self,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<f64, MetricError> {
        if width != self.reference.width() || height != self.reference.height() {
            return Err(MetricError::DimensionMismatch {
                reference: (self.reference.width(), self.reference.height()),
                candidate: (width, height),
            });
        }
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let lut = jpxl_core::color::srgb8_to_linear_lut();
        let s1 = crate::reference::downscale_srgb8_to_scale1(rgb, lut, w, h, self.executor);
        let w1 = u32::try_from(crate::pyramid::half(w)).unwrap_or(u32::MAX);
        let h1 = u32::try_from(crate::pyramid::half(h)).unwrap_or(u32::MAX);
        let [r, g, b] = &s1;
        let view = LinearRgbView::new(w1, h1, r, g, b)?;
        let res = self
            .metric
            .score_surrogate_prescaled(&self.reference, view, self.executor)?;
        if self.low_memory {
            self.metric.release_scratch();
        }
        Ok(res.score)
    }

    /// Fast half-resolution surrogate SSIMULACRA2 score of an 8-bit sRGB frame
    /// transformed pixel-wise by `map_px` without allocating a full-resolution
    /// mapped RGB buffer (`~4x` faster than canonical scoring and zero `6.2 MB`
    /// 1080p intermediate allocation). Bit-identical to materialising the mapped
    /// RGB frame and calling [`Self::score_srgb8_surrogate`].
    ///
    /// # Errors
    ///
    /// [`MetricError`] if dimensions do not match or the frame is too small for
    /// a half-resolution scale.
    pub fn score_mapped_srgb8_surrogate(
        &mut self,
        width: u32,
        height: u32,
        rgb: &[u8],
        map_px: &(impl Fn([u8; 3]) -> [u8; 3] + Sync),
    ) -> Result<f64, MetricError> {
        if width != self.reference.width() || height != self.reference.height() {
            return Err(MetricError::DimensionMismatch {
                reference: (self.reference.width(), self.reference.height()),
                candidate: (width, height),
            });
        }
        let w = usize::try_from(width).unwrap_or(usize::MAX);
        let h = usize::try_from(height).unwrap_or(usize::MAX);
        let lut = jpxl_core::color::srgb8_to_linear_lut();
        let s1 = crate::reference::downscale_mapped_srgb8_to_scale1(
            rgb,
            lut,
            w,
            h,
            self.executor,
            map_px,
        );
        let w1 = u32::try_from(crate::pyramid::half(w)).unwrap_or(u32::MAX);
        let h1 = u32::try_from(crate::pyramid::half(h)).unwrap_or(u32::MAX);
        let [r, g, b] = &s1;
        let view = LinearRgbView::new(w1, h1, r, g, b)?;
        let res = self
            .metric
            .score_surrogate_prescaled(&self.reference, view, self.executor)?;
        if self.low_memory {
            self.metric.release_scratch();
        }
        Ok(res.score)
    }

    /// How many candidates have been scored.
    #[must_use]
    pub const fn evaluations(&self) -> u32 {
        self.evaluations
    }

    /// Bytes of source-side metric state retained for the search.
    #[must_use]
    pub fn reference_bytes(&self) -> usize {
        self.reference.retained_bytes()
            + self.hybrid.as_ref().map_or(0, |(_, m)| m.retained_bytes())
    }
}

impl PlanRenderEvaluator<'_> {
    /// Renders `candidate` and scores it canonically, with the surrogate
    /// score alongside when `want_surrogate` asks for it.
    fn evaluate_with(
        &mut self,
        candidate: &ValidatedPixelPlan,
        want_surrogate: bool,
    ) -> jpxl_encode_policy::Result<PerceptualObservation> {
        // The previous probe's planes are done with; hand their allocations
        // back so this render reuses them instead of allocating three more.
        self.renderer
            .recycle_planes(core::mem::take(&mut self.linear));
        // The decimated surrogate render runs first: it borrows those
        // full-capacity planes for its half-resolution output and
        // `surrogate_of` recycles them again, so the canonical render below
        // still resizes in place.
        let (surrogate_score, surrogate_millis) = self.surrogate_of(want_surrogate, candidate);
        let render_start = std::time::Instant::now();
        let (width, height, linear) = self
            .renderer
            .render_linear_at_depth_with(candidate, self.bits_per_sample, self.executor)
            .map_err(|_| PolicyError::Unsupported {
                what: "a candidate plan the renderer could not reconstruct",
            })?;
        self.linear = linear;
        if let Some((ref alpha, premul)) = self.alpha_linear {
            composite_over_checkerboard(width, &mut self.linear, alpha, premul);
        }
        let render_millis = u64::try_from(render_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let [r, g, b] = &self.linear;
        let view =
            LinearRgbView::new(width, height, r, g, b).map_err(|_| PolicyError::Unsupported {
                what: "a rendered frame whose planes do not match its dimensions",
            })?;
        let metric_start = std::time::Instant::now();
        let (score, partial_errors) = if let Some((hybrid_scorer, mask)) = &mut self.hybrid {
            let res = hybrid_scorer
                .score(&self.reference, mask, view, self.executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose dimensions differ from the source",
                })?;
            let partials = self
                .rejection_shadow
                .then(|| HybridPerceptual::cumulative_partial_errors(&res));
            (res.score, partials)
        } else {
            let result = self
                .metric
                .score(&self.reference, view, self.executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose dimensions differ from the source",
                })?;
            let partials = self
                .rejection_shadow
                .then(|| cumulative_partial_errors(&result.scales));
            (result.score, partials)
        };
        let metric_millis = u64::try_from(metric_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.evaluations = self.evaluations.saturating_add(1);
        Ok(PerceptualObservation {
            score,
            surrogate_score,
            surrogate_millis,
            render_millis: Some(render_millis),
            metric_millis: Some(metric_millis),
            partial_errors,
        })
    }
}

impl PerceptualEvaluator for PlanRenderEvaluator<'_> {
    fn evaluate(
        &mut self,
        candidate: &ValidatedPixelPlan,
    ) -> jpxl_encode_policy::Result<PerceptualObservation> {
        self.evaluate_with(candidate, self.surrogate_shadow)
    }

    fn evaluate_owned(
        &mut self,
        candidate: ValidatedPixelPlan,
    ) -> jpxl_encode_policy::Result<(PerceptualObservation, Option<ValidatedPixelPlan>)> {
        self.evaluate_owned_for_navigation(candidate, false)
    }

    fn evaluate_owned_for_navigation(
        &mut self,
        candidate: ValidatedPixelPlan,
        with_surrogate: bool,
    ) -> jpxl_encode_policy::Result<(PerceptualObservation, Option<ValidatedPixelPlan>)> {
        let want_surrogate = with_surrogate || self.surrogate_shadow;
        if !self.low_memory {
            let observation = self.evaluate_with(&candidate, want_surrogate)?;
            return Ok((observation, Some(candidate)));
        }

        // The decimated surrogate render runs first (see `evaluate_with`).
        let (surrogate_score, surrogate_millis) = self.surrogate_of(want_surrogate, &candidate);

        // Streamed large-frame SSIMULACRA2 path: streams 256-row VarDCT strips
        // straight into scale-0's 32-row moment rings and scale-1 downscale,
        // avoiding all four full-frame `f32` candidate/restoration buffers
        // (`planes`, `aux`, `padded`, and scale-0 `linear`/`xyb`).
        let has_render_ext = candidate.plan().extensions.as_ref().is_some_and(|ext| {
            ext.effective_upsampling() > 1
                || !ext.patches.is_empty()
                || !ext.splines.is_empty()
                || ext.noise.is_some()
        });
        if self.hybrid.is_none() && !has_render_ext {
            let eval_start = std::time::Instant::now();
            let renderer = &mut self.renderer;
            let bits = self.bits_per_sample;
            let executor = self.executor;
            let alpha_ref = self.alpha_linear.as_ref();
            let width_u = usize::try_from(self.reference.width()).unwrap_or(usize::MAX);
            let mut comp_strip: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let s0_out = self.metric.score_streamed_scale0(
                &self.reference,
                executor,
                |on_batch| -> jpxl_encode_policy::Result<()> {
                    let rendered = renderer
                        .render_linear_at_depth_streamed_with(
                            &candidate,
                            bits,
                            executor,
                            |y0, b| {
                                if let Some((alpha, premul)) = alpha_ref {
                                    let len = b[0].len();
                                    for (dst, src) in comp_strip.iter_mut().zip(b) {
                                        dst.resize(len, 0.0);
                                        dst.copy_from_slice(src);
                                    }
                                    composite_strip_over_checkerboard(
                                        width_u,
                                        y0,
                                        &mut comp_strip,
                                        alpha,
                                        *premul,
                                    );
                                    on_batch(
                                        y0,
                                        [
                                            comp_strip[0].as_slice(),
                                            comp_strip[1].as_slice(),
                                            comp_strip[2].as_slice(),
                                        ],
                                    )
                                } else {
                                    on_batch(y0, b)
                                }
                            },
                        )
                        .map_err(|_| PolicyError::Unsupported {
                            what: "a candidate plan the renderer could not reconstruct",
                        })?;
                    rendered?;
                    Ok(())
                },
            )?;
            let (s0_terms, scale1_rgb) = s0_out.map_err(|_| PolicyError::Unsupported {
                what: "a candidate whose dimensions differ from the source",
            })?;
            // Release renderer scratch before scoring scales 1..N; keep the
            // compact coefficient payload (`candidate`) alive so the quality
            // controller can emit the finalist directly without rebuilding the
            // cover, CfL, and quantization from scratch. During
            // `score_streamed_scale0`, `candidate` was already live alongside
            // renderer scratch, so returning it does not raise peak RSS.
            self.renderer.release_scratch();
            let result = self
                .metric
                .finish_from_scale1(&self.reference, s0_terms, scale1_rgb, executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose dimensions differ from the source",
                })?;
            self.metric.release_scratch();
            let partials = self
                .rejection_shadow
                .then(|| cumulative_partial_errors(&result.scales));
            let total_ms = u64::try_from(eval_start.elapsed().as_millis()).unwrap_or(u64::MAX);
            self.evaluations = self.evaluations.saturating_add(1);
            return Ok((
                PerceptualObservation {
                    score: result.score,
                    surrogate_score,
                    surrogate_millis,
                    render_millis: None,
                    metric_millis: Some(total_ms),
                    partial_errors: partials,
                },
                Some(candidate),
            ));
        }

        let render_start = std::time::Instant::now();
        let (width, height, mut linear) = self
            .renderer
            .render_linear_at_depth_with(&candidate, self.bits_per_sample, self.executor)
            .map_err(|_| PolicyError::Unsupported {
                what: "a candidate plan the renderer could not reconstruct",
            })?;
        if let Some((ref alpha, premul)) = self.alpha_linear {
            composite_over_checkerboard(width, &mut linear, alpha, premul);
        }
        let render_millis = u64::try_from(render_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        // Once reconstruction is complete, the coefficient payload is not
        // needed for this score. Exact finalists are rebuilt deterministically
        // by the policy if this rung survives navigation.
        drop(candidate);
        // Large-frame path: holding spare full-resolution planes between
        // probes would raise the search's resident peak, so free the
        // renderer's scratch before the metric allocates its own.
        self.renderer.release_scratch();
        let metric_start = std::time::Instant::now();
        let (score, partial_errors) = if let Some((hybrid_scorer, mask)) = &mut self.hybrid {
            let [r, g, b] = &linear;
            let view = LinearRgbView::new(width, height, r, g, b).map_err(|_| {
                PolicyError::Unsupported {
                    what: "a rendered frame whose planes do not match its dimensions",
                }
            })?;
            let res = hybrid_scorer
                .score(&self.reference, mask, view, self.executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose dimensions differ from the source",
                })?;
            hybrid_scorer.release_scratch();
            let partials = self
                .rejection_shadow
                .then(|| HybridPerceptual::cumulative_partial_errors(&res));
            (res.score, partials)
        } else {
            let result = self
                .metric
                .score_owned(&self.reference, width, height, linear, self.executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose dimensions differ from the source",
                })?;
            self.metric.release_scratch();
            let partials = self
                .rejection_shadow
                .then(|| cumulative_partial_errors(&result.scales));
            (result.score, partials)
        };
        let metric_millis = u64::try_from(metric_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.evaluations = self.evaluations.saturating_add(1);
        Ok((
            PerceptualObservation {
                score,
                surrogate_score,
                surrogate_millis,
                render_millis: Some(render_millis),
                metric_millis: Some(metric_millis),
                partial_errors,
            },
            None,
        ))
    }

    fn supports_surrogate(&self) -> bool {
        self.metric_kind == PerceptualMetric::Ssimulacra2
    }

    fn evaluate_surrogate_owned(
        &mut self,
        candidate: ValidatedPixelPlan,
    ) -> jpxl_encode_policy::Result<Option<PerceptualObservation>> {
        if candidate.plan().extensions.is_some() || self.alpha_linear.is_some() {
            drop(candidate);
            return Ok(None);
        }
        // The previous probe's planes come back as render scratch, exactly as
        // on the canonical path; a surrogate probe never pays a
        // full-resolution restoration, colour pass or metric.
        self.renderer
            .recycle_planes(core::mem::take(&mut self.linear));
        let start = std::time::Instant::now();
        let (width, height, half) = self
            .renderer
            .render_linear_at_depth_decimated_with(&candidate, self.bits_per_sample, self.executor)
            .map_err(|_| PolicyError::Unsupported {
                what: "a candidate plan the renderer could not reconstruct",
            })?;
        // A surrogate observation can never become a finalist, so the
        // coefficient payload is never needed again.
        drop(candidate);
        if self.low_memory {
            self.renderer.release_scratch();
        }
        let result = {
            let [r, g, b] = &half;
            let view = LinearRgbView::new(width, height, r, g, b).map_err(|_| {
                PolicyError::Unsupported {
                    what: "a rendered frame whose planes do not match its dimensions",
                }
            })?;
            self.metric
                .score_surrogate_prescaled(&self.reference, view, self.executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose reference pyramid has no surrogate scale",
                })?
        };
        let millis = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.low_memory {
            // Holding spare planes between probes would raise the search's
            // resident peak; the next render reallocates.
            self.metric.release_scratch();
        } else {
            // Keep the (usually full-capacity) plane allocations circulating
            // for whichever render runs next.
            self.renderer.recycle_planes(half);
        }
        self.evaluations = self.evaluations.saturating_add(1);
        Ok(Some(PerceptualObservation {
            score: result.score,
            surrogate_score: Some(result.score),
            surrogate_millis: Some(millis),
            render_millis: None,
            metric_millis: None,
            partial_errors: None,
        }))
    }

    fn evaluate_surrogate(
        &mut self,
        candidate: &ValidatedPixelPlan,
    ) -> jpxl_encode_policy::Result<Option<PerceptualObservation>> {
        let has_render_ext = candidate.plan().extensions.as_ref().is_some_and(|ext| {
            ext.effective_upsampling() > 1
                || !ext.patches.is_empty()
                || !ext.splines.is_empty()
                || ext.noise.is_some()
        });
        if self.hybrid.is_some() || has_render_ext {
            return Ok(None);
        }
        let start = std::time::Instant::now();
        let w = usize::try_from(self.reference.width()).unwrap_or(usize::MAX);
        let h = usize::try_from(self.reference.height()).unwrap_or(usize::MAX);
        if w < 16 || h < 16 {
            return Ok(None);
        }
        let hw = w.div_ceil(2);
        let hh = h.div_ceil(2);
        let hlen = hw.saturating_mul(hh);
        let mut scale1: [Vec<f32>; 3] =
            [vec![0.0f32; hlen], vec![0.0f32; hlen], vec![0.0f32; hlen]];
        let renderer = &mut self.renderer;
        let bits = self.bits_per_sample;
        let executor = self.executor;
        let alpha_ref = self.alpha_linear.as_ref();
        let mut comp_strip: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        // Stream full-res 256-row linear-RGB strips directly into exact
        // linear-light 2x2 box-downscaled Scale-1 planes, skipping all 15
        // Scale-0 recursive IIR blurs while avoiding the XYB-space Jensen
        // distortion of coefficient-domain decimation.
        let rendered = renderer
            .render_linear_at_depth_streamed_with(
                candidate,
                bits,
                executor,
                |y0, b| -> jpxl_encode_policy::Result<()> {
                    let planes_ref: [&[f32]; 3] = if let Some((alpha, premul)) = alpha_ref {
                        let len = b[0].len();
                        for (dst, src) in comp_strip.iter_mut().zip(b) {
                            dst.resize(len, 0.0);
                            dst.copy_from_slice(src);
                        }
                        composite_strip_over_checkerboard(w, y0, &mut comp_strip, alpha, *premul);
                        [
                            comp_strip[0].as_slice(),
                            comp_strip[1].as_slice(),
                            comp_strip[2].as_slice(),
                        ]
                    } else {
                        b
                    };
                    let strip_rows = planes_ref[0].len() / w.max(1);
                    let last_local_y = strip_rows.saturating_sub(1);
                    let last_x = w.saturating_sub(1);
                    let out_y0 = y0 / 2;
                    let out_rows = strip_rows.div_ceil(2);
                    for (ch, src) in planes_ref.iter().enumerate() {
                        let Some(dst) = scale1.get_mut(ch) else {
                            continue;
                        };
                        for dy in 0..out_rows {
                            let oy = out_y0 + dy;
                            if oy >= hh {
                                break;
                            }
                            let ry0 = (dy * 2).min(last_local_y);
                            let ry1 = (dy * 2 + 1).min(last_local_y);
                            let row0 = ry0.saturating_mul(w);
                            let row1 = ry1.saturating_mul(w);
                            let out_base = oy.saturating_mul(hw);
                            let full_pairs = w / 2;
                            if let (Some(s0), Some(s1), Some(o)) = (
                                src.get(row0..row0.saturating_add(full_pairs * 2)),
                                src.get(row1..row1.saturating_add(full_pairs * 2)),
                                dst.get_mut(out_base..out_base.saturating_add(full_pairs)),
                            ) {
                                for ((p0, p1), slot) in
                                    s0.chunks_exact(2).zip(s1.chunks_exact(2)).zip(o.iter_mut())
                                {
                                    if let (&[a, b0], &[c, d]) = (p0, p1) {
                                        *slot = (a + b0 + c + d) * 0.25;
                                    }
                                }
                            }
                            if full_pairs < hw {
                                let v0 = src.get(row0 + last_x).copied().unwrap_or(0.0);
                                let v1 = src.get(row1 + last_x).copied().unwrap_or(0.0);
                                if let Some(slot) = dst.get_mut(out_base + full_pairs) {
                                    *slot = (v0 + v0 + v1 + v1) * 0.25;
                                }
                            }
                        }
                    }
                    Ok(())
                },
            )
            .map_err(|_| PolicyError::Unsupported {
                what: "a candidate plan the renderer could not reconstruct",
            })?;
        rendered?;
        if self.low_memory {
            self.renderer.release_scratch();
        }
        let hw_u32 = u32::try_from(hw).unwrap_or(u32::MAX);
        let hh_u32 = u32::try_from(hh).unwrap_or(u32::MAX);
        let result = {
            let [r, g, b] = &scale1;
            let view = LinearRgbView::new(hw_u32, hh_u32, r, g, b).map_err(|_| {
                PolicyError::Unsupported {
                    what: "a rendered frame whose planes do not match its dimensions",
                }
            })?;
            self.metric
                .score_surrogate_prescaled(&self.reference, view, self.executor)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a candidate whose reference pyramid has no surrogate scale",
                })?
        };
        let millis = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.low_memory {
            self.metric.release_scratch();
        }
        self.evaluations = self.evaluations.saturating_add(1);
        Ok(Some(PerceptualObservation {
            score: result.score,
            surrogate_score: Some(result.score),
            surrogate_millis: Some(millis),
            render_millis: None,
            metric_millis: None,
            partial_errors: None,
        }))
    }

    fn metric_version(&self) -> &'static str {
        match self.metric_kind {
            PerceptualMetric::Ssimulacra2 => METRIC_VERSION,
            PerceptualMetric::Hybrid => HYBRID_METRIC_VERSION,
        }
    }
}

/// Composites planar linear-light RGB over a deterministic 8x8 neutral
/// checkerboard (`0.25` / `0.75`) using `alpha` (`[0, 1]`), so transparent pixels
/// carry zero RGB distortion weight and semi-transparent edges are weighted by
/// their rendered opacity.
fn composite_strip_over_checkerboard(
    width: usize,
    y0: usize,
    strip: &mut [Vec<f32>; 3],
    alpha: &[f32],
    premultiplied: bool,
) {
    let w = width.max(1);
    let len = strip[0].len();
    let start_idx = y0.saturating_mul(w);
    let Some(a_slice) = alpha.get(start_idx..start_idx.saturating_add(len)) else {
        return;
    };
    let [sr, sg, sb] = strip;
    for (local_idx, &a_raw) in a_slice.iter().enumerate() {
        let a = a_raw.clamp(0.0, 1.0);
        if a >= 1.0 {
            continue;
        }
        let abs_idx = start_idx + local_idx;
        let x = abs_idx % w;
        let y = abs_idx / w;
        let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
            0.25f32
        } else {
            0.75f32
        };
        let one_minus_a_bg = (1.0 - a) * bg;
        if let Some(c) = sr.get_mut(local_idx) {
            *c = if premultiplied {
                *c + one_minus_a_bg
            } else {
                *c * a + one_minus_a_bg
            };
        }
        if let Some(c) = sg.get_mut(local_idx) {
            *c = if premultiplied {
                *c + one_minus_a_bg
            } else {
                *c * a + one_minus_a_bg
            };
        }
        if let Some(c) = sb.get_mut(local_idx) {
            *c = if premultiplied {
                *c + one_minus_a_bg
            } else {
                *c * a + one_minus_a_bg
            };
        }
    }
}

fn composite_over_checkerboard(
    width: u32,
    planes: &mut [Vec<f32>; 3],
    alpha: &[f32],
    premultiplied: bool,
) {
    let w = (width as usize).max(1);
    for (idx, &a_raw) in alpha.iter().enumerate() {
        let a = a_raw.clamp(0.0, 1.0);
        if a >= 1.0 {
            continue;
        }
        let x = idx % w;
        let y = idx / w;
        let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
            0.25f32
        } else {
            0.75f32
        };
        for plane in planes.iter_mut() {
            if let Some(c) = plane.get_mut(idx) {
                *c = if premultiplied {
                    *c + (1.0 - a) * bg
                } else {
                    *c * a + (1.0 - a) * bg
                };
            }
        }
    }
}

/// Splits interleaved 4-channel RGBA into linear RGB planes composited over the
/// deterministic dual-tone checkerboard PLUS normalized alpha in one parallel
/// banded pass over `executor` (bit-identical to serial deinterleave + composite).
fn deinterleave_rgba_checkerboard_with<T: Copy + Sync>(
    width: u32,
    rgba: &[T],
    premultiplied: bool,
    executor: &EncodeExecutor,
    convert_rgb: impl Fn(T) -> f32 + Sync,
    convert_alpha: impl Fn(T) -> f32 + Sync,
) -> ([Vec<f32>; 3], Vec<f32>) {
    let pixels = rgba.len() / 4;
    let mut r = vec![0.0f32; pixels];
    let mut g = vec![0.0f32; pixels];
    let mut b = vec![0.0f32; pixels];
    let mut a = vec![0.0f32; pixels];
    if pixels == 0 {
        return ([r, g, b], a);
    }
    let w = usize::try_from(width).unwrap_or(usize::MAX).max(1);
    let band_len = w.saturating_mul(64);
    let bands = crate::bands::mutable_bands(vec![&mut r, &mut g, &mut b, &mut a], band_len);
    let conv_rgb = &convert_rgb;
    let conv_a = &convert_alpha;
    let _ = executor.map_ordered(bands.len(), |index| {
        if let Some(mut outs) = bands.take(index)
            && outs.len() == 4
        {
            let ap = outs.pop().unwrap_or(&mut []);
            let bp = outs.pop().unwrap_or(&mut []);
            let gp = outs.pop().unwrap_or(&mut []);
            let rp = outs.pop().unwrap_or(&mut []);
            let px0 = index.saturating_mul(band_len);
            let start = px0.saturating_mul(4);
            let end = start
                .saturating_add(rp.len().saturating_mul(4))
                .min(rgba.len());
            if let Some(src) = rgba.get(start..end) {
                for (local_i, ((((px, rv), gv), bv), av)) in src
                    .chunks_exact(4)
                    .zip(rp.iter_mut())
                    .zip(gp.iter_mut())
                    .zip(bp.iter_mut())
                    .zip(ap.iter_mut())
                    .enumerate()
                {
                    if let [cr, cg, cb, ca] = *px {
                        let mut lr = conv_rgb(cr);
                        let mut lg = conv_rgb(cg);
                        let mut lb = conv_rgb(cb);
                        let la = conv_a(ca);
                        *av = la;
                        let ac = la.clamp(0.0, 1.0);
                        if ac < 1.0 {
                            let abs_idx = px0 + local_i;
                            let x = abs_idx % w;
                            let y = abs_idx / w;
                            let bg = if ((x / 8) + (y / 8)).is_multiple_of(2) {
                                0.25f32
                            } else {
                                0.75f32
                            };
                            let oma_bg = (1.0 - ac) * bg;
                            if premultiplied {
                                lr += oma_bg;
                                lg += oma_bg;
                                lb += oma_bg;
                            } else {
                                lr = lr * ac + oma_bg;
                                lg = lg * ac + oma_bg;
                                lb = lb * ac + oma_bg;
                            }
                        }
                        *rv = lr;
                        *gv = lg;
                        *bv = lb;
                    }
                }
            }
        }
        Ok::<(), core::convert::Infallible>(())
    });
    ([r, g, b], a)
}

/// Splits interleaved 3-channel RGB into three planes through `convert`,
/// banded across `executor`'s workers so large frames avoid a serial copy.
fn deinterleave_rgb_with<T: Copy + Sync>(
    width: u32,
    rgb: &[T],
    executor: &EncodeExecutor,
    convert: impl Fn(T) -> f32 + Sync,
) -> [Vec<f32>; 3] {
    let pixels = rgb.len() / 3;
    let mut r = vec![0.0f32; pixels];
    let mut g = vec![0.0f32; pixels];
    let mut b = vec![0.0f32; pixels];
    if pixels == 0 {
        return [r, g, b];
    }
    let band_len = usize::try_from(width)
        .unwrap_or(usize::MAX)
        .max(1)
        .saturating_mul(64);
    let bands = crate::bands::mutable_bands(vec![&mut r, &mut g, &mut b], band_len);
    let convert_ref = &convert;
    let _ = executor.map_ordered(bands.len(), |index| {
        if let Some(mut outs) = bands.take(index)
            && outs.len() == 3
        {
            let bp = outs.pop().unwrap_or(&mut []);
            let gp = outs.pop().unwrap_or(&mut []);
            let rp = outs.pop().unwrap_or(&mut []);
            let start = index.saturating_mul(band_len).saturating_mul(3);
            let end = start
                .saturating_add(rp.len().saturating_mul(3))
                .min(rgb.len());
            if let Some(src) = rgb.get(start..end) {
                for (((px, rv), gv), bv) in src
                    .chunks_exact(3)
                    .zip(rp.iter_mut())
                    .zip(gp.iter_mut())
                    .zip(bp.iter_mut())
                {
                    if let [cr, cg, cb] = *px {
                        *rv = convert_ref(cr);
                        *gv = convert_ref(cg);
                        *bv = convert_ref(cb);
                    }
                }
            }
        }
        Ok::<(), core::convert::Infallible>(())
    });
    [r, g, b]
}
