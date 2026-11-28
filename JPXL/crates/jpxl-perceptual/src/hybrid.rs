//! Clean-room hybrid perceptual scorer (`"jpxl-hybrid-perceptual-1"`).
//!
//! Combines canonical 6-scale SSIMULACRA2 with [`crate::ringing`]'s
//! full-resolution locally-masked $L_8$ edge-ringing penalty before the
//! monotone `0..=100` score remap. This preserves:
//! * exact `100.0` on identical images (`raw_error == 0.0`);
//! * bit-reproducibility across worker counts;
//! * certified non-negative scale-by-scale early rejection (`ringing_error >= 0`
//!   is evaluated at scale 0, so `partial_errors` remains an exact lower bound
//!   on `raw_error`).

use crate::blur::Blur;
use crate::executor::BandExecutor;
use crate::reference::{PrecomputedReference, ReferenceRetention, convert_planes};
use crate::ringing::{ReferenceMask, RingingResult, score_ringing_xyb};
use crate::ssimulacra2::{ScaleTerms, Ssimulacra2, cumulative_partial_errors, remap};
use crate::{LinearRgbView, MetricError, SerialExecutor};

/// Calibration weight coupling the dimensionless $L_8$ ringing norm into
/// SSIMULACRA2's pre-remap raw-error currency.
pub const HYBRID_RINGING_WEIGHT: f64 = 0.35;

/// Result of a hybrid perceptual comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridResult {
    /// Combined perceptual score in `..=100.0` (`100.0` = identical).
    pub score: f64,
    /// Pure canonical SSIMULACRA2 score of the same pair.
    pub ssimulacra2_score: f64,
    /// Total raw error before [`remap`] (`ssimulacra2_error + ringing_error`).
    pub raw_error: f64,
    /// Canonical SSIMULACRA2 component of `raw_error`.
    pub ssimulacra2_error: f64,
    /// Scale-0 ringing component (`HYBRID_RINGING_WEIGHT * ringing.l8_norm`).
    pub ringing_error: f64,
    /// Detailed scale-0 ringing norms.
    pub ringing: RingingResult,
    /// Canonical SSIMULACRA2 per-scale terms.
    pub scales: Vec<ScaleTerms>,
}

/// Reusable hybrid candidate-side scorer.
#[derive(Debug, Default)]
pub struct HybridPerceptual {
    ssim2: Ssimulacra2,
    cand_xyb: [Vec<f32>; 3],
    cand_mu: [Vec<f32>; 3],
    blur: Blur,
}

impl HybridPerceptual {
    /// Creates a new scorer with empty scratch buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Releases full-frame scratch allocations.
    #[cfg(feature = "evaluator")]
    pub(crate) fn release_scratch(&mut self) {
        *self = Self::new();
    }

    /// Scores `candidate` against `reference` and `mask`.
    ///
    /// # Errors
    ///
    /// [`MetricError::DimensionMismatch`] if candidate dimensions differ from
    /// `reference`.
    pub fn score(
        &mut self,
        reference: &PrecomputedReference,
        mask: &ReferenceMask,
        candidate: LinearRgbView<'_>,
        executor: &dyn BandExecutor,
    ) -> Result<HybridResult, MetricError> {
        let ssim_res = self.ssim2.score(reference, candidate, executor)?;
        let w = usize::try_from(candidate.width()).unwrap_or(usize::MAX);
        let h = usize::try_from(candidate.height()).unwrap_or(usize::MAX);
        let pixels = w * h;
        for plane in &mut self.cand_xyb {
            crate::bands::zeroed_in_place(plane, pixels);
        }
        convert_planes(
            [candidate.r(), candidate.g(), candidate.b()],
            &mut self.cand_xyb,
            w,
            executor,
        );
        let ringing = score_ringing_xyb(
            mask,
            reference,
            &self.cand_xyb,
            &mut self.cand_mu,
            &mut self.blur,
            executor,
        );
        let ringing_error = HYBRID_RINGING_WEIGHT * ringing.l8_norm;
        let raw_error = ssim_res.raw_error + ringing_error;
        Ok(HybridResult {
            score: remap(raw_error),
            ssimulacra2_score: ssim_res.score,
            raw_error,
            ssimulacra2_error: ssim_res.raw_error,
            ringing_error,
            ringing,
            scales: ssim_res.scales,
        })
    }

    /// Certified non-decreasing cumulative partial errors for `result`,
    /// closing exactly on `result.raw_error`.
    #[must_use]
    pub fn cumulative_partial_errors(result: &HybridResult) -> Vec<f64> {
        let mut partials = cumulative_partial_errors(&result.scales);
        for p in &mut partials {
            *p += result.ringing_error;
        }
        partials
    }
}

/// Convenience one-shot hybrid comparison on the calling thread.
///
/// # Errors
///
/// Any [`MetricError`] raised by reference preparation or scoring.
pub fn score_pair_hybrid(
    reference: LinearRgbView<'_>,
    candidate: LinearRgbView<'_>,
) -> Result<HybridResult, MetricError> {
    let prepared =
        PrecomputedReference::new(reference, ReferenceRetention::Moments, &SerialExecutor)?;
    let mask = ReferenceMask::new(&prepared, &SerialExecutor);
    HybridPerceptual::new().score(&prepared, &mask, candidate, &SerialExecutor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScopedThreadExecutor;

    #[test]
    fn identical_images_score_exact_hundred_and_match_across_threads() {
        let (w, h) = (128u32, 96u32);
        let n = (w * h) as usize;
        let plane: Vec<f32> = (0..n)
            .map(|i| {
                let x = u32::try_from(i).unwrap_or(0) % w;
                if x < w / 2 { 0.08 } else { 0.85 }
            })
            .collect();
        let view = LinearRgbView::new(w, h, &plane, &plane, &plane).expect("valid view");
        let identical = score_pair_hybrid(view, view).expect("scores");
        assert_eq!(identical.score, 100.0);
        assert_eq!(identical.raw_error, 0.0);
        assert_eq!(identical.ringing.l8_norm, 0.0);

        let mut ringed = plane.clone();
        // Inject localized Gibbs-like oscillation on the flat side of the step edge.
        for y in 16..80u32 {
            for dx in 1..6u32 {
                let idx = (y * w + (w / 2 - dx)) as usize;
                let sign = if dx % 2 == 0 { 1.0f32 } else { -1.0f32 };
                if let Some(slot) = ringed.get_mut(idx) {
                    *slot = (*slot + sign * 0.035).clamp(0.0, 1.0);
                }
            }
        }
        let cand_view = LinearRgbView::new(w, h, &ringed, &ringed, &ringed).expect("valid view");
        let serial = score_pair_hybrid(view, cand_view).expect("serial");
        let threaded_exec = ScopedThreadExecutor { workers: 4 };
        let prep = PrecomputedReference::new(view, ReferenceRetention::Moments, &threaded_exec)
            .expect("ref");
        let mask = ReferenceMask::new(&prep, &threaded_exec);
        let threaded = HybridPerceptual::new()
            .score(&prep, &mask, cand_view, &threaded_exec)
            .expect("threaded");
        assert_eq!(serial.score.to_bits(), threaded.score.to_bits());
        assert!(serial.score < serial.ssimulacra2_score);

        // Certified bound check.
        let partials = HybridPerceptual::cumulative_partial_errors(&serial);
        for pair in partials.windows(2) {
            if let [a, b] = pair {
                assert!(b >= a);
            }
        }
        if let Some(&last) = partials.last() {
            assert!((last - serial.raw_error).abs() < 1e-12);
        }
    }

    #[test]
    fn localized_flat_side_edge_ringing_is_penalized_over_three_times_uniform_l2_noise() {
        let (w, h) = (256u32, 256u32);
        let n = (w * h) as usize;
        let mut ref_plane = vec![0.15f32; n];
        for y in 0..h {
            for x in (w / 2)..w {
                if let Some(slot) = ref_plane.get_mut((y * w + x) as usize) {
                    *slot = 0.85;
                }
            }
        }

        // Candidate A: localized ringing in a narrow strip on the flat side of the step edge.
        let mut ringed = ref_plane.clone();
        let mut sq_sum = 0.0f64;
        for y in 32..224u32 {
            for dx in 1..=4u32 {
                let idx = (y * w + (w / 2 - dx)) as usize;
                let delta = if dx % 2 == 0 { 0.04f32 } else { -0.04f32 };
                if let Some(slot) = ringed.get_mut(idx) {
                    *slot += delta;
                    sq_sum += f64::from(delta) * f64::from(delta);
                }
            }
        }

        // Candidate B: uniform checkerboard noise with the exact same global L2 SSE!
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let uniform_amp = (sq_sum / n as f64).sqrt() as f32;
        let uniform: Vec<f32> = ref_plane
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let idx = u32::try_from(i).unwrap_or(0);
                let x = idx % w;
                let y = idx / w;
                if (x + y).is_multiple_of(2) {
                    v + uniform_amp
                } else {
                    v - uniform_amp
                }
            })
            .collect();

        let ref_view =
            LinearRgbView::new(w, h, &ref_plane, &ref_plane, &ref_plane).expect("ref view");
        let ring_view = LinearRgbView::new(w, h, &ringed, &ringed, &ringed).expect("ring view");
        let unif_view = LinearRgbView::new(w, h, &uniform, &uniform, &uniform).expect("unif view");

        let ring_res = score_pair_hybrid(ref_view, ring_view).expect("ring score");
        let unif_res = score_pair_hybrid(ref_view, unif_view).expect("unif score");
        assert!(
            ring_res.ringing.l8_norm > 3.0 * unif_res.ringing.l8_norm,
            "localized edge ringing L8 ({}) must exceed 3x uniform L2-matched noise ({})",
            ring_res.ringing.l8_norm,
            unif_res.ringing.l8_norm
        );
    }
}
