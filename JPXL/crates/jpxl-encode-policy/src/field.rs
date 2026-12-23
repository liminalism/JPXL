//! The desired-quantization field: `Encoder-plan1.md` §7.1's perceptual field
//! on the 8x8 atom grid, and §7.2's factorization of it into the integers the
//! wire can carry.
//!
//! # The model
//!
//! Per atom, the field holds a **log-step adjustment in octaves** relative to
//! the frame's base quantizer: `+1.0` means "quantize this atom one octave
//! coarser than the baseline", `-1.0` one octave finer. Log space because
//! quantization scales multiply (§7.1).
//!
//! The signal is the x265-family variance deviation: an atom's activity
//! `log2(1 + variance)` compared to the frame mean of the same quantity,
//! scaled by a strength and clamped. Two directions exist and they are honest
//! opposites:
//!
//! * [`AqMode::Masking`] — busy atoms coarser, flat atoms finer. Texture can
//!   mask quantization noise and flat regions can band, but corpus measurements
//!   found this single-pass activity signal worse than a neutral field.
//! * [`AqMode::Uniform`] — busy atoms finer, flat atoms coarser. Busy atoms
//!   carry the largest reconstruction error at a uniform quantizer, so
//!   spending there equalizes error across the frame; this is the direction
//!   the slice-17 exit criterion ("spatial quality uniformity improves")
//!   measures directly.
//!
//! Chroma activity is folded into the luma term at a fixed down-weight —
//! chroma carries less perceptual rate than luma, so it modulates rather than
//! matches the luma vote.
//!
//! # The factorization (§7.2)
//!
//! The wire has one frame `global_scale` and one integer `HfMul >= 1` per
//! varblock. **`HfMul` runs the same counter-intuitive way as
//! `global_scale`**: I.2.1 divides by it (`Mul = (1 << 16) / (global_scale *
//! HfMul)`), so a *larger* `HfMul` is a *finer* quantizer — at baseline
//! `HfMul = 1` a varblock can only be refined, never coarsened. Bidirectional
//! adjustment is still representable exactly: halve `global_scale`, double
//! `quant_lf` (the LF step divides by their product, so every LF integer is
//! unchanged), and set the *baseline* `HfMul` to `2 x` the requested one, so
//! the baseline HF denominator `global_scale * HfMul` is exactly unchanged
//! too. `HfMul` one below the baseline is then one octave **coarser** and
//! one octave finer sits above. The caller falls back to refine-only
//! (adjustments clamped at `<= 0`) when the factorization is not
//! representable — see `AqSetup` in the crate root.

use jpxl_encode::vardct::ids::HfMul;

use crate::analysis::AnalysisAtlas;

/// How the adaptive-quantization field is pointed, if at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AqMode {
    /// No field: every varblock at the request's `HfMul`, byte-identical to
    /// a constant-mul encode. Phase 5G promoted this for target-rate requests
    /// after it won Butteraugli on all twelve representative corpus cells.
    Off,
    /// Perceptual masking: busy coarser, flat finer.
    ///
    /// Historical fixed-quantizer/type default. Target-rate requests select
    /// [`AqMode::Off`] explicitly after the Phase 5G corpus gate.
    #[default]
    Masking,
    /// Error equalization: busy finer, flat coarser.
    Uniform,
    /// Phase Q3: perceptual masking on a fine lattice.
    ///
    /// Same activity signal as [`AqMode::Masking`], but (1) each atom's
    /// activity is eroded to the minimum over its 3x3 neighbourhood, so an
    /// atom bordering flat content stays finely quantized (busy neighbours do
    /// not mask errors that bleed into the flat side of an edge), and (2) the
    /// field is carried on a sixteenth-octave `HfMul` lattice around a
    /// baseline of [`FINE_BASELINE`] rather than the half-octave lattice
    /// around 2. On that lattice a coarsening of half an octave is a real
    /// half octave, where the legacy lattice rounds it to a full one — which
    /// is what the Phase 4J/5A "AQ is a net loss" screens actually measured.
    FineMasking,
    /// The sign-mirror of [`AqMode::FineMasking`] (busy finer, flat coarser)
    /// on the same eroded activity and fine lattice; a research arm.
    FineUniform,
    /// Phase Q3: refine-only edge field on the fine lattice. An atom is
    /// refined by `strength` octaves per octave of activity it has *above the
    /// quietest atom in its 3x3 neighbourhood* (clamped), so a block that
    /// carries a strong edge next to flat content — where the Butteraugli
    /// hot spots against `cjxl` sit — spends more, while uniform texture and
    /// uniform flatness stay at the baseline. No atom is coarsened; the rate
    /// loop funds the refinement from the global scale.
    EdgeRefine,
    /// True contrast-masked AQ on the fine lattice: separates interior
    /// stochastic texture (`erode_min_3x3(noise_mad_y)` -> gentle coarsening)
    /// from flat-bordered step edges (`dynamic_range_y * flat_side_asymmetry_y`
    /// -> refinement, never coarsened) and dark/smooth gradients, smoothed
    /// along scanlines so `BlockInfo` `HfMul` transitions stay compact.
    EdgeMasked,
    /// Pass 4C compact-lattice psychovisual contrast-masking AQ (`baseline = 6`,
    /// `HfMul` in `3..=12`): uses pure high-frequency Laplacian texture
    /// (`erode_min_3x3(noise_mad_y)`, never total pixel variance so clean edges
    /// and gradients are never coarsened) modulated by Weber luminance
    /// sensitivity (`mean_xyb[1]`), keeping `BlockInfo` row-1 residuals tiny.
    CompactMasked,
    /// Phase 2A multi-scale psychovisual spatial masking AQ (`baseline = 8`,
    /// `HfMul` in `4..=16`): couples 3x3-eroded HF contrast masking, dark/mid-
    /// tone Weber sensitivity, flat-bordered step-edge protection, smooth-block
    /// `Y_lp`/`blk8` refinement, and 2D edge-preserving smoothing so `BlockInfo`
    /// row-1 overhead stays compact while shifting bits from masked texture to
    /// visible low-frequency luma and clean edges.
    PsychovisualMasked,
    /// Multi-scale texture-vs-edge spatial masking AQ (`baseline = 6`, `HfMul`
    /// in `3..=12`): separates strictly interior isotropic texture
    /// (`erode_min_3x3` of orientation-penalized Laplacian+std activity) from
    /// coherent step edges (`dilate_max_3x3` halo guard) and smooth low-freq
    /// luma/dark gradients (`Y_lp`/`blk8` protection).
    MultiScaleMasked,
}

/// The `HfMul` baseline the fine lattice is factored around: `global_scale`
/// is divided by it and `quant_lf` multiplied by it, so the wire baseline is
/// unchanged and one `HfMul` step is a `1/16` octave near the baseline.
pub const FINE_BASELINE: u32 = 16;

/// Compact `HfMul` baseline for [`AqMode::CompactMasked`]: `HfMul` stays in
/// `3..=12`, keeping `BlockInfo` row-1 Modular residuals compact while giving
/// ~15–20% step granularity.
pub const COMPACT_BASELINE: u32 = 6;

/// Psychovisual `HfMul` baseline for [`AqMode::PsychovisualMasked`]: `HfMul`
/// stays in `2..=8` (`baseline = 4`), balancing fine masking resolution
/// against compact `BlockInfo` row-1 Modular residuals.
pub const PSYCHOVISUAL_BASELINE: u32 = 4;

/// The x265-family strength: how many octaves of adjustment one octave of
/// activity deviation buys. `0.25` keeps the default field inside `+-1`
/// octave on natural content, which is what the `HfMul` integer lattice
/// around a baseline of 2 can actually represent.
const AQ_STRENGTH: f32 = 0.25;

/// Hard clamp on the per-atom adjustment, in octaves. One octave either way:
/// the lattice `{1, 2, 3, 4, ...}` around baseline 2 cannot express more than
/// `-1` octave finer anyway, and unbounded coarsening blurs.
const AQ_CLAMP: f32 = 1.0;

/// [`AqMode::EdgeRefine`]'s default neighbour-contrast dead zone, in octaves
/// of activity: on the standing 4 MP photograph 8% of atoms exceed it.
const EDGE_CONTRAST: f32 = 6.0;

/// The chroma share of an atom's activity (Prangnell-style luma+chroma
/// activity, down-weighted).
const CHROMA_AQ_WEIGHT: f32 = 0.35;

/// XYB is roughly unit-range float; variances are rescaled to 8-bit-squared
/// units before the `log2(1 + v)` activity so the constants above mean the
/// same thing they mean in the 8-bit literature.
const VARIANCE_TO_8BIT: f32 = 255.0 * 255.0;

/// The three constants that shape the perceptual field, as data.
///
/// [`AQ_STRENGTH`], [`AQ_CLAMP`] and [`CHROMA_AQ_WEIGHT`] came from the
/// 8-bit x265-family literature. Phase 4J swept them against Butteraugli and
/// SSIMULACRA2; every non-zero tuning lost to a neutral field on the measured
/// photo, so these values now describe only the non-default masking control.
///
/// [`Self::default()`] is exactly the historical constants, so an untouched
/// request encodes byte-for-byte as before.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AqTuning {
    /// Octaves of quantizer adjustment per octave of activity deviation.
    pub strength: f32,
    /// Hard clamp on the per-atom adjustment, in octaves, both directions.
    pub clamp: f32,
    /// How much an atom's chroma activity counts relative to its luma.
    pub chroma_weight: f32,
    /// [`AqMode::EdgeRefine`] only: octaves of activity an atom must sit
    /// above the quietest atom of its 3x3 neighbourhood before it counts as
    /// an edge and is refined.
    pub edge_contrast: f32,
}

impl Default for AqTuning {
    fn default() -> Self {
        Self {
            strength: AQ_STRENGTH,
            clamp: AQ_CLAMP,
            chroma_weight: CHROMA_AQ_WEIGHT,
            edge_contrast: EDGE_CONTRAST,
        }
    }
}

impl AqTuning {
    /// Clamps every knob into a range the `HfMul` lattice can express, so a
    /// sweep cannot ask for a field the wire cannot carry.
    ///
    /// `strength` and `chroma_weight` are non-negative; `clamp` is at least a
    /// half-octave (the lattice's own step — below that every adjustment snaps
    /// to zero and the field is neutral) and at most two octaves.
    #[must_use]
    pub fn sanitised(self) -> Self {
        Self {
            strength: if self.strength.is_finite() {
                self.strength.clamp(0.0, 4.0)
            } else {
                AQ_STRENGTH
            },
            clamp: if self.clamp.is_finite() {
                self.clamp.clamp(0.5, 2.0)
            } else {
                AQ_CLAMP
            },
            chroma_weight: if self.chroma_weight.is_finite() {
                self.chroma_weight.clamp(0.0, 4.0)
            } else {
                CHROMA_AQ_WEIGHT
            },
            edge_contrast: if self.edge_contrast.is_finite() {
                self.edge_contrast.clamp(0.0, 16.0)
            } else {
                EDGE_CONTRAST
            },
        }
    }
}

/// §7.1's `DesiredQuantField`: one log-step adjustment per 8x8 atom, in
/// octaves relative to the frame baseline.
#[derive(Debug, Clone)]
pub struct DesiredQuantField {
    width: u32,
    adj: Box<[f32]>,
    /// Whether the field is carried on the fine/compact integer lattice
    /// (no half-octave snapping) or the legacy baseline-2 lattice.
    fine: bool,
    /// Preferred wire `HfMul` baseline (`2` legacy, `6` compact, `16` fine).
    preferred_baseline: u32,
}

/// Erodes an activity grid: each atom takes the minimum over its 3x3
/// neighbourhood (clamped at the frame edge).
fn erode_min_3x3(activity: &[f32], width: u32, height: u32) -> Vec<f32> {
    let w = usize::try_from(width).unwrap_or(0);
    let h = usize::try_from(height).unwrap_or(0);
    let mut out = Vec::with_capacity(activity.len());
    for y in 0..h {
        for x in 0..w {
            let mut m = f32::INFINITY;
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    if let Some(&v) = activity.get(ny * w + nx) {
                        m = m.min(v);
                    }
                }
            }
            out.push(if m.is_finite() { m } else { 0.0 });
        }
    }
    out
}

impl DesiredQuantField {
    /// Builds the field from the atlas at the default tuning, or `None` for
    /// [`AqMode::Off`].
    #[must_use]
    pub fn from_atlas(atlas: &AnalysisAtlas, mode: AqMode) -> Option<Self> {
        Self::from_atlas_tuned(atlas, mode, AqTuning::default())
    }

    /// As [`Self::from_atlas`], with the perceptual constants supplied rather
    /// than inherited. `AqTuning::default()` reproduces `from_atlas` exactly.
    #[must_use]
    pub fn from_atlas_tuned(atlas: &AnalysisAtlas, mode: AqMode, tuning: AqTuning) -> Option<Self> {
        let tuning = tuning.sanitised();
        let (sign, fine) = match mode {
            AqMode::Off => return None,
            AqMode::Masking => (1.0f32, false),
            AqMode::Uniform => (-1.0f32, false),
            AqMode::FineMasking => (1.0f32, true),
            AqMode::FineUniform => (-1.0f32, true),
            AqMode::EdgeRefine => (-1.0f32, true),
            AqMode::EdgeMasked => {
                return Some(Self::build_edge_masked(atlas, tuning));
            }
            AqMode::CompactMasked => {
                return Some(Self::build_compact_masked(atlas, tuning));
            }
            AqMode::PsychovisualMasked => {
                return Some(Self::build_psychovisual_masked(atlas, tuning));
            }
            AqMode::MultiScaleMasked => {
                return Some(Self::build_multiscale_masked(atlas, tuning));
            }
        };
        let edge_refine = mode == AqMode::EdgeRefine;
        let grid = atlas.grid();
        let count = usize::try_from(grid.area()).unwrap_or(0);

        let mut activity = Vec::with_capacity(count);
        let mut sum = 0.0f64;
        for atom_y in 0..grid.height {
            for atom_x in 0..grid.width {
                let a = atlas.atom(atom_x, atom_y).map_or(0.0, |f| {
                    let luma = (1.0 + f.variance_xyb[1] * VARIANCE_TO_8BIT).log2();
                    let chroma = (1.0
                        + (f.variance_xyb[0] + f.variance_b_minus_y) * VARIANCE_TO_8BIT)
                        .log2();
                    luma + tuning.chroma_weight * chroma
                });
                activity.push(a);
            }
        }
        if edge_refine {
            // Contrast against the quietest neighbour, not the frame mean.
            let eroded = erode_min_3x3(&activity, grid.width, grid.height);
            let adj = activity
                .iter()
                .zip(eroded.iter())
                // Below the contrast dead zone an atom is not an edge at all;
                // the lattice's own one-octave bound caps the refinement.
                .map(|(&a, &m)| sign * tuning.strength * (a - m - tuning.edge_contrast).max(0.0))
                .collect();
            return Some(Self {
                width: grid.width,
                adj,
                fine,
                preferred_baseline: FINE_BASELINE,
            });
        }
        if fine {
            activity = erode_min_3x3(&activity, grid.width, grid.height);
        }
        for &a in &activity {
            sum += f64::from(a);
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a mean of f32 activities is far inside f32 range"
        )]
        let mean = if count > 0 {
            (sum / count as f64) as f32
        } else {
            0.0
        };

        let adj = activity
            .into_iter()
            .map(|a| (sign * tuning.strength * (a - mean)).clamp(-tuning.clamp, tuning.clamp))
            .collect();
        Some(Self {
            width: grid.width,
            adj,
            fine,
            preferred_baseline: if fine { FINE_BASELINE } else { 2 },
        })
    }

    /// Whether the field is carried on a continuous integer `HfMul` lattice.
    #[must_use]
    pub fn is_fine(&self) -> bool {
        self.fine
    }

    /// Preferred wire `HfMul` baseline (`2` legacy, `6` compact, `16` fine).
    #[must_use]
    pub fn target_baseline(&self) -> u32 {
        self.preferred_baseline
    }

    /// Whether every atom's snapped adjustment is zero: the field would
    /// assign the baseline everywhere, so carrying the §7.2 factorization's
    /// non-zero `mul` row would cost bytes and buy nothing. The caller treats
    /// a neutral field exactly like [`AqMode::Off`].
    #[must_use]
    pub fn is_neutral(&self) -> bool {
        if self.fine {
            let baseline = HfMul::new(self.preferred_baseline).unwrap_or(HfMul::MIN);
            self.adj.iter().all(|&a| mul_of(baseline, a) == baseline)
        } else {
            self.adj.iter().all(|a| (a * 2.0).round() == 0.0)
        }
    }

    /// The adjustment of atom `(x, y)`, zero outside the grid.
    #[must_use]
    pub fn adj_at(&self, x: u32, y: u32) -> f32 {
        let index = usize::try_from(u64::from(y) * u64::from(self.width) + u64::from(x))
            .unwrap_or(usize::MAX);
        self.adj.get(index).copied().unwrap_or(0.0)
    }

    /// §7.2: the integer `HfMul` for a varblock footprint of `rows x cols`
    /// atoms at `(bx, by)` (frame-global atom coordinates), around
    /// `baseline`.
    ///
    /// The footprint's adjustments are averaged in log space (they are log
    /// steps), optionally capped at zero for the refine-only fallback, and
    /// the multiplier `baseline * 2^-adj` — the sign flip because a larger
    /// `HfMul` is *finer* — is rounded to the nearest legal integer.
    #[must_use]
    pub fn mul_for_footprint(
        &self,
        bx: u32,
        by: u32,
        rows: u32,
        cols: u32,
        baseline: HfMul,
        refine_only: bool,
    ) -> HfMul {
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for dy in 0..rows {
            for dx in 0..cols {
                sum += self.adj_at(bx + dx, by + dy);
                count += 1;
            }
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "footprints are at most 16 atoms"
        )]
        let mut adj = if count > 0 { sum / count as f32 } else { 0.0 };
        // §7.2 wants a compact, predictable `HfMul` distribution: the legacy
        // field is snapped to the half-octave lattice, so a frame carries at
        // most the five values of [`mul_lattice`] and the `mul` row's
        // residuals stay small and repetitive. The fine lattice keeps the
        // continuous adjustment and lets `mul_of` round it to the nearest of
        // the [`FINE_BASELINE`]-anchored integers.
        if self.fine {
            // The fine lattice spans exactly one octave either way.
            adj = adj.clamp(-1.0, 1.0);
        } else {
            adj = (adj * 2.0).round() / 2.0;
        }
        if refine_only {
            adj = adj.min(0.0);
        }
        mul_of(baseline, adj)
    }

    /// Builds [`AqMode::EdgeMasked`] from single-pass `AtomFeatures`:
    ///
    /// 1. Interior stochastic texture (`erode_min_3x3` of Laplacian MAD) earns
    ///    conservative coarsening (`<= +0.40` octaves), and ONLY when surrounded
    ///    by genuinely noisy 3x3 neighbours with low flat-side asymmetry.
    /// 2. Flat-bordered step edges (high `dynamic_range_y` paired with either
    ///    high intra-atom `flat_side_asymmetry_y` or a sharp drop to a quiet
    ///    3x3 neighbour) are refined (`-0.55..0.0` octaves) and **never**
    ///    coarsened.
    /// 3. Separable forward-backward quadratic smoothing along rows and columns
    ///    eliminates isolated single-atom `HfMul` spikes so `BlockInfo`'s
    ///    `mul` row compresses cleanly.
    fn build_edge_masked(atlas: &AnalysisAtlas, tuning: AqTuning) -> Self {
        let grid = atlas.grid();
        let w = usize::try_from(grid.width).unwrap_or(0);
        let h = usize::try_from(grid.height).unwrap_or(0);
        let count = w.saturating_mul(h);
        if count == 0 {
            return Self {
                width: grid.width,
                adj: Box::new([]),
                fine: true,
                preferred_baseline: FINE_BASELINE,
            };
        }

        let mut noise_oct = Vec::with_capacity(count);
        let mut act_oct = Vec::with_capacity(count);
        let mut edge_risk = Vec::with_capacity(count);
        for y in 0..grid.height {
            for x in 0..grid.width {
                let Some(f) = atlas.atom(x, y) else {
                    noise_oct.push(0.0);
                    act_oct.push(0.0);
                    edge_risk.push(0.0);
                    continue;
                };
                let mad_var = f.noise_mad_y * f.noise_mad_y * VARIANCE_TO_8BIT;
                noise_oct.push((1.0 + mad_var).log2());
                let luma = (1.0 + f.variance_xyb[1] * VARIANCE_TO_8BIT).log2();
                let chroma =
                    (1.0 + (f.variance_xyb[0] + f.variance_b_minus_y) * VARIANCE_TO_8BIT).log2();
                act_oct.push(luma + tuning.chroma_weight * chroma);
                // Step-edge amplitude in 8-bit units (`0..~255`) gated by
                // flat-side variance asymmetry and gradient coherence.
                let amp_8bit = (f.dynamic_range_y * 255.0).clamp(0.0, 255.0);
                let asym = f.flat_side_asymmetry_y.clamp(0.0, 1.0);
                let coh = f.orientation_coherence_y.clamp(0.0, 1.0);
                let risk =
                    ((amp_8bit - 10.0).max(0.0) / 48.0).clamp(0.0, 1.5) * asym.max(0.35 * coh);
                edge_risk.push(risk);
            }
        }

        let eroded_noise = erode_min_3x3(&noise_oct, grid.width, grid.height);
        let eroded_act = erode_min_3x3(&act_oct, grid.width, grid.height);
        let mut noise_sum = 0.0f64;
        for &n in &eroded_noise {
            noise_sum += f64::from(n);
        }
        #[allow(clippy::cast_possible_truncation, reason = "mean of f32 log2 values")]
        let noise_mean = (noise_sum / count as f64) as f32;

        let scale = (tuning.strength / AQ_STRENGTH.max(1e-6)).clamp(0.0, 4.0);
        let max_coarse = (0.40 * scale).min(tuning.clamp);
        let max_refine = (0.55 * scale).min(tuning.clamp);

        let mut raw = Vec::with_capacity(count);
        for i in 0..count {
            let n_eroded = eroded_noise.get(i).copied().unwrap_or(0.0);
            let a_here = act_oct.get(i).copied().unwrap_or(0.0);
            let a_min = eroded_act.get(i).copied().unwrap_or(0.0);
            let neighbour_jump = ((a_here - a_min - 3.5).max(0.0) * 0.08).clamp(0.0, 0.45);
            let intra_edge = edge_risk.get(i).copied().unwrap_or(0.0) * 0.35;
            let edge_refine = (intra_edge.max(neighbour_jump) * scale).clamp(0.0, max_refine);

            // Coarsen only interior stochastic texture whose 3x3 eroded noise
            // exceeds both an absolute floor (`2.5` octaves) and the frame mean,
            // and never when edge protection triggered.
            let tex_excess = (n_eroded - noise_mean.max(2.5)).max(0.0);
            let tex_coarsen = if edge_refine > 0.04 {
                0.0
            } else {
                (0.12 * scale * tex_excess).clamp(0.0, max_coarse)
            };
            raw.push(tex_coarsen - edge_refine);
        }

        // Separable 1D forward-backward IIR smoothing (`alpha = 0.25`) damps
        // isolated 1-atom `HfMul` jitter while preserving edge valleys: if an
        // atom had strict edge refinement (`raw < -0.05`), clamp smoothed `<= 0`
        // so smoothing against a noisy neighbour can never coarsen an edge!
        let mut smoothed = raw.clone();
        const ALPHA: f32 = 0.22;
        for y in 0..h {
            let row_start = y * w;
            for x in 1..w {
                let prev = smoothed.get(row_start + x - 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA) * *cur + ALPHA * prev;
                }
            }
            for x in (0..w.saturating_sub(1)).rev() {
                let next = smoothed.get(row_start + x + 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA) * *cur + ALPHA * next;
                }
            }
        }
        for (s, &r) in smoothed.iter_mut().zip(raw.iter()) {
            if r < -0.02 {
                *s = s.min(0.0).min(r * 0.75);
            }
            *s = s.clamp(-tuning.clamp, tuning.clamp);
        }

        // Re-center mean to ~0 only when the field is non-zero so global_scale
        // keeps its calibrated meaning on mixed scenes (never pushing protected
        // edges positive).
        let smoothed_sum: f64 = smoothed.iter().map(|&v| f64::from(v)).sum();
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean of clamped f32 octave adjustments stays far inside f32"
        )]
        let smoothed_mean = (smoothed_sum / count as f64) as f32;
        if smoothed_mean.abs() > 1e-6 {
            for (s, &r) in smoothed.iter_mut().zip(raw.iter()) {
                *s -= smoothed_mean;
                if r < -0.02 {
                    *s = s.min(0.0);
                }
                *s = s.clamp(-tuning.clamp, tuning.clamp);
            }
        }
        Self {
            width: grid.width,
            adj: smoothed.into_boxed_slice(),
            fine: true,
            preferred_baseline: FINE_BASELINE,
        }
    }

    /// Builds [`AqMode::CompactMasked`] on the compact `baseline = 6` lattice
    /// (`HfMul` in `3..=12`):
    ///
    /// 1. Uses pure high-frequency Laplacian MAD (`noise_mad_y`, eroded across
    ///    the 3x3 neighbourhood) as the masking signal so clean edges and smooth
    ///    ramps are **never** mistaken for texture.
    /// 2. Modulates sensitivity by Weber luminance (`mean_xyb[1]`): darker and
    ///    mid-tone blocks receive slightly finer quantization while bright high-
    ///    texture blocks absorb gentle coarsening.
    /// 3. Smooths horizontally and clamps amplitude to `±0.35` octaves (scaled
    ///    by `tuning.strength / AQ_STRENGTH`) so `BlockInfo`'s `mul` row stays
    ///    tightly clustered around `6` (`4..=8`).
    fn build_compact_masked(atlas: &AnalysisAtlas, tuning: AqTuning) -> Self {
        let grid = atlas.grid();
        let w = usize::try_from(grid.width).unwrap_or(0);
        let h = usize::try_from(grid.height).unwrap_or(0);
        let count = w.saturating_mul(h);
        if count == 0 {
            return Self {
                width: grid.width,
                adj: Box::new([]),
                fine: true,
                preferred_baseline: COMPACT_BASELINE,
            };
        }

        let mut hf_oct = Vec::with_capacity(count);
        let mut luma_mean = Vec::with_capacity(count);
        let mut edge_prot = Vec::with_capacity(count);
        for y in 0..grid.height {
            for x in 0..grid.width {
                let Some(f) = atlas.atom(x, y) else {
                    hf_oct.push(0.0);
                    luma_mean.push(0.5);
                    edge_prot.push(0.0);
                    continue;
                };
                let mad_var = f.noise_mad_y * f.noise_mad_y * VARIANCE_TO_8BIT;
                hf_oct.push((1.0 + mad_var).log2());
                luma_mean.push(f.mean_xyb[1].clamp(0.0, 1.0));
                let amp_8bit = (f.dynamic_range_y * 255.0).clamp(0.0, 255.0);
                let prot = ((amp_8bit - 14.0).max(0.0) / 64.0).clamp(0.0, 1.0)
                    * f.flat_side_asymmetry_y.clamp(0.0, 1.0);
                edge_prot.push(prot);
            }
        }
        let eroded_hf = erode_min_3x3(&hf_oct, grid.width, grid.height);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean of f32 log2 HF activity stays far inside f32"
        )]
        let mean_hf = (eroded_hf.iter().map(|&v| f64::from(v)).sum::<f64>() / count as f64) as f32;
        let scale = (tuning.strength / AQ_STRENGTH.max(1e-6)).clamp(0.0, 4.0);
        let cap = (0.35 * scale).min(tuning.clamp);

        let mut raw = Vec::with_capacity(count);
        for i in 0..count {
            let hf = eroded_hf.get(i).copied().unwrap_or(0.0);
            let y_m = luma_mean.get(i).copied().unwrap_or(0.5);
            let prot = edge_prot.get(i).copied().unwrap_or(0.0);
            // Positive = coarser on high-HF stochastic texture; negative = finer
            // on smooth dark/mid-tones and flat-bordered edges.
            let weber = (y_m - 0.35) * 0.12;
            let tex = (hf - mean_hf) * 0.085;
            let edge = -prot * 0.25;
            let a = if prot > 0.15 {
                (edge * scale).clamp(-cap, 0.0)
            } else {
                ((tex + weber) * scale).clamp(-cap, cap)
            };
            raw.push(a);
        }

        // Light separable horizontal IIR smoothing keeps scanline `mul` diffs small.
        let mut smoothed = raw.clone();
        const ALPHA: f32 = 0.30;
        for y in 0..h {
            let row_start = y * w;
            for x in 1..w {
                let prev = smoothed.get(row_start + x - 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA) * *cur + ALPHA * prev;
                }
            }
            for x in (0..w.saturating_sub(1)).rev() {
                let next = smoothed.get(row_start + x + 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA) * *cur + ALPHA * next;
                }
            }
        }
        // Zero-center so the global scale keeps its calibrated operating point.
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean of clamped f32 octave adjustments stays far inside f32"
        )]
        let mean_s = (smoothed.iter().map(|&v| f64::from(v)).sum::<f64>() / count as f64) as f32;
        for (s, &r) in smoothed.iter_mut().zip(raw.iter()) {
            *s -= mean_s;
            if r < -0.05 {
                *s = s.min(0.0);
            }
            *s = s.clamp(-cap, cap);
        }
        Self {
            width: grid.width,
            adj: smoothed.into_boxed_slice(),
            fine: true,
            preferred_baseline: COMPACT_BASELINE,
        }
    }

    /// Builds [`AqMode::PsychovisualMasked`] on the `baseline = 8` lattice
    /// (`HfMul` in `4..=16`):
    ///
    /// - Coarsens ONLY interior stochastic HF texture (`erode_min_3x3(noise_mad_y)`
    ///   above a noise floor), never clean edges or smooth ramps.
    /// - Protects dark/mid-tone smooth blocks (`Y_lp` / banding protection) and
    ///   flat-bordered step edges (`flat_side_asymmetry_y * dynamic_range_y`).
    /// - Applies light separable 2D (horizontal + vertical) edge-preserving
    ///   smoothing so `BlockInfo` row-1 residuals compress tightly.
    fn build_psychovisual_masked(atlas: &AnalysisAtlas, tuning: AqTuning) -> Self {
        let grid = atlas.grid();
        let w = usize::try_from(grid.width).unwrap_or(0);
        let h = usize::try_from(grid.height).unwrap_or(0);
        let count = w.saturating_mul(h);
        if count == 0 {
            return Self {
                width: grid.width,
                adj: Box::new([]),
                fine: true,
                preferred_baseline: PSYCHOVISUAL_BASELINE,
            };
        }

        let mut hf_oct = Vec::with_capacity(count);
        let mut luma_mean = Vec::with_capacity(count);
        let mut edge_prot = Vec::with_capacity(count);
        let mut smooth_flag = Vec::with_capacity(count);
        for y in 0..grid.height {
            for x in 0..grid.width {
                let Some(f) = atlas.atom(x, y) else {
                    hf_oct.push(0.0);
                    luma_mean.push(0.5);
                    edge_prot.push(0.0);
                    smooth_flag.push(0.0);
                    continue;
                };
                let mad_var = f.noise_mad_y * f.noise_mad_y * VARIANCE_TO_8BIT;
                let hf = (1.0 + mad_var).log2();
                hf_oct.push(hf);
                luma_mean.push(f.mean_xyb[1].clamp(0.0, 1.0));
                let amp_8bit = (f.dynamic_range_y * 255.0).clamp(0.0, 255.0);
                let prot = ((amp_8bit - 12.0).max(0.0) / 56.0).clamp(0.0, 1.2)
                    * f.flat_side_asymmetry_y
                        .clamp(0.0, 1.0)
                        .max(0.30 * f.orientation_coherence_y.clamp(0.0, 1.0));
                edge_prot.push(prot);
                // Smooth low-HF block (gradient/skin/sky) sensitive to `Y_lp` / `blk8`.
                let sm = (1.0 - (hf / 2.2).clamp(0.0, 1.0)) * (1.0 - prot.clamp(0.0, 1.0));
                smooth_flag.push(sm);
            }
        }
        let eroded_hf = erode_min_3x3(&hf_oct, grid.width, grid.height);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean of f32 log2 HF activity stays far inside f32"
        )]
        let mean_hf = (eroded_hf.iter().map(|&v| f64::from(v)).sum::<f64>() / count as f64) as f32;
        let scale = (tuning.strength / AQ_STRENGTH.max(1e-6)).clamp(0.0, 4.0);
        let cap = (0.45 * scale).min(tuning.clamp);

        let mut raw = Vec::with_capacity(count);
        for i in 0..count {
            let hf = eroded_hf.get(i).copied().unwrap_or(0.0);
            let y_m = luma_mean.get(i).copied().unwrap_or(0.5);
            let prot = edge_prot.get(i).copied().unwrap_or(0.0);
            let sm = smooth_flag.get(i).copied().unwrap_or(0.0);
            // Weber sensitivity: darks/midtones slightly finer, brights absorb slight coarsening.
            let weber = (y_m - 0.40) * 0.14;
            // Texture masking: coarsen only interior stochastic texture above baseline.
            let tex = ((hf - mean_hf.max(1.8)) * 0.11).clamp(-0.20, 0.42);
            // Protect clean edges and smooth low-HF luma regions.
            let smooth_refine = -0.10 * sm;
            let edge_refine = -0.28 * prot;
            let a = if prot > 0.12 {
                (edge_refine * scale).clamp(-cap, 0.0)
            } else {
                ((tex + weber + smooth_refine) * scale).clamp(-cap, cap)
            };
            raw.push(a);
        }

        // Separable 2D IIR smoothing (horizontal + vertical) keeps `BlockInfo`
        // row-1 residuals tiny while clamping protected edge valleys `<= 0`.
        let mut smoothed = raw.clone();
        const ALPHA_X: f32 = 0.28;
        const ALPHA_Y: f32 = 0.20;
        for y in 0..h {
            let row_start = y * w;
            for x in 1..w {
                let prev = smoothed.get(row_start + x - 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA_X) * *cur + ALPHA_X * prev;
                }
            }
            for x in (0..w.saturating_sub(1)).rev() {
                let next = smoothed.get(row_start + x + 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA_X) * *cur + ALPHA_X * next;
                }
            }
        }
        for x in 0..w {
            for y in 1..h {
                let prev = smoothed.get((y - 1) * w + x).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(y * w + x) {
                    *cur = (1.0 - ALPHA_Y) * *cur + ALPHA_Y * prev;
                }
            }
            for y in (0..h.saturating_sub(1)).rev() {
                let next = smoothed.get((y + 1) * w + x).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(y * w + x) {
                    *cur = (1.0 - ALPHA_Y) * *cur + ALPHA_Y * next;
                }
            }
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean of clamped f32 octave adjustments stays far inside f32"
        )]
        let mean_s = (smoothed.iter().map(|&v| f64::from(v)).sum::<f64>() / count as f64) as f32;
        for (s, &r) in smoothed.iter_mut().zip(raw.iter()) {
            *s -= mean_s;
            if r < -0.04 {
                *s = s.min(0.0);
            }
            *s = s.clamp(-cap, cap);
        }
        Self {
            width: grid.width,
            adj: smoothed.into_boxed_slice(),
            fine: true,
            preferred_baseline: PSYCHOVISUAL_BASELINE,
        }
    }

    /// Builds [`AqMode::MultiScaleMasked`] on the compact `baseline = 6` lattice
    /// (`HfMul` in `3..=12`), explicitly separating interior isotropic masking
    /// texture from directional step edges (with a 1-block halo guard) and
    /// smooth low-frequency luma / dark gradients (`Y_lp` / `blk8`).
    fn build_multiscale_masked(atlas: &AnalysisAtlas, tuning: AqTuning) -> Self {
        let grid = atlas.grid();
        let w = usize::try_from(grid.width).unwrap_or(0);
        let h = usize::try_from(grid.height).unwrap_or(0);
        let count = w.saturating_mul(h);
        if count == 0 {
            return Self {
                width: grid.width,
                adj: Box::new([]),
                fine: true,
                preferred_baseline: COMPACT_BASELINE,
            };
        }

        let mut raw_tex = Vec::with_capacity(count);
        let mut raw_edge = Vec::with_capacity(count);
        let mut std_8_vec = Vec::with_capacity(count);
        let mut luma_mean = Vec::with_capacity(count);
        for y in 0..grid.height {
            for x in 0..grid.width {
                let Some(f) = atlas.atom(x, y) else {
                    raw_tex.push(0.0);
                    raw_edge.push(0.0);
                    std_8_vec.push(0.0);
                    luma_mean.push(0.5);
                    continue;
                };
                let mad_8 = (f.noise_mad_y * 255.0).max(0.0);
                let std_8 = f.variance_xyb[1].max(0.0).sqrt() * 255.0;
                let coh = f.orientation_coherence_y.clamp(0.0, 1.0);
                let asym = f.flat_side_asymmetry_y.clamp(0.0, 1.0);
                let isotropy = (1.0 - 0.85 * coh) * (1.0 - 0.90 * asym);
                let energy = 0.70 * mad_8 * mad_8 + 0.30 * std_8 * std_8;
                raw_tex.push((1.0 + energy).log2() * isotropy);

                let amp_8 = (f.dynamic_range_y * 255.0).clamp(0.0, 255.0);
                let edge = ((amp_8 - 10.0).max(0.0) / 45.0).clamp(0.0, 1.25) * asym.max(0.45 * coh);
                raw_edge.push(edge);
                std_8_vec.push(std_8);
                luma_mean.push(f.mean_xyb[1].clamp(0.0, 1.0));
            }
        }

        let interior_tex = erode_min_3x3(&raw_tex, grid.width, grid.height);
        // 3x3 halo-protected edge guard: full weight on self, 0.55x on immediate
        // neighbours so ringing cannot spill across a sharp edge boundary.
        let mut edge_guard = Vec::with_capacity(count);
        for y in 0..h {
            for x in 0..w {
                let self_e = raw_edge.get(y * w + x).copied().unwrap_or(0.0);
                let mut neigh_max = 0.0f32;
                for ny in y.saturating_sub(1)..(y + 2).min(h) {
                    for nx in x.saturating_sub(1)..(x + 2).min(w) {
                        if nx == x && ny == y {
                            continue;
                        }
                        if let Some(&v) = raw_edge.get(ny * w + nx) {
                            neigh_max = neigh_max.max(v);
                        }
                    }
                }
                edge_guard.push(self_e.max(0.55 * neigh_max));
            }
        }

        let scale = (tuning.strength / AQ_STRENGTH.max(1e-6)).clamp(0.0, 4.0);
        let cap = (0.55 * scale).min(tuning.clamp);
        let mut raw = Vec::with_capacity(count);
        for i in 0..count {
            let itex = interior_tex.get(i).copied().unwrap_or(0.0);
            let eg = edge_guard.get(i).copied().unwrap_or(0.0);
            let s8 = std_8_vec.get(i).copied().unwrap_or(0.0);
            let ym = luma_mean.get(i).copied().unwrap_or(0.5);

            let tex_coarsen = ((itex - 1.8).max(0.0) * 0.14).clamp(0.0, 0.55);
            let smooth = (1.0 - (s8 / 8.0).clamp(0.0, 1.0)) * (1.0 - eg.clamp(0.0, 1.0));
            let weber_dark = (0.45 - ym).clamp(-0.30, 0.45);
            let smooth_refine =
                -0.18 * smooth - 0.22 * weber_dark.max(0.0) + 0.08 * (-weber_dark).max(0.0);
            let a = if eg > 0.12 {
                (-0.32 * eg * scale).clamp(-cap, 0.0)
            } else {
                ((tex_coarsen + smooth_refine) * scale).clamp(-cap, cap)
            };
            raw.push(a);
        }

        // Separable 2D IIR smoothing keeps `BlockInfo` row-1 Modular cost tiny
        // while keeping edge-guard blocks strictly `<= 0`.
        let mut smoothed = raw.clone();
        const ALPHA_X: f32 = 0.28;
        const ALPHA_Y: f32 = 0.22;
        for y in 0..h {
            let row_start = y * w;
            for x in 1..w {
                let prev = smoothed.get(row_start + x - 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA_X) * *cur + ALPHA_X * prev;
                }
            }
            for x in (0..w.saturating_sub(1)).rev() {
                let next = smoothed.get(row_start + x + 1).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(row_start + x) {
                    *cur = (1.0 - ALPHA_X) * *cur + ALPHA_X * next;
                }
            }
        }
        for x in 0..w {
            for y in 1..h {
                let prev = smoothed.get((y - 1) * w + x).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(y * w + x) {
                    *cur = (1.0 - ALPHA_Y) * *cur + ALPHA_Y * prev;
                }
            }
            for y in (0..h.saturating_sub(1)).rev() {
                let next = smoothed.get((y + 1) * w + x).copied().unwrap_or(0.0);
                if let Some(cur) = smoothed.get_mut(y * w + x) {
                    *cur = (1.0 - ALPHA_Y) * *cur + ALPHA_Y * next;
                }
            }
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean of clamped f32 octave adjustments stays far inside f32"
        )]
        let mean_s = (smoothed.iter().map(|&v| f64::from(v)).sum::<f64>() / count as f64) as f32;
        for (i, s) in smoothed.iter_mut().enumerate() {
            *s -= mean_s;
            if edge_guard.get(i).copied().unwrap_or(0.0) > 0.12 {
                *s = s.min(0.0);
            }
            *s = s.clamp(-cap, cap);
        }
        Self {
            width: grid.width,
            adj: smoothed.into_boxed_slice(),
            fine: true,
            preferred_baseline: COMPACT_BASELINE,
        }
    }
}

/// Interoperable upper bound on `HfMul = 1 + BlockInfo.mul` (18181-1 G.2.4;
/// reference decoders clamp `raw_quant` to `1..=256`).
pub const MAX_INTEROP_HF_MUL: u32 = 256;

/// The multiplier at `baseline * 2^-adj` (`adj` in octaves-coarser; larger
/// `HfMul` is finer), rounded to the nearest legal integer and capped one
/// octave finer than the baseline — refinement beyond that buys quality the
/// request did not ask for.
fn mul_of(baseline: HfMul, adj: f32) -> HfMul {
    let base = baseline.get();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [1, 2 * baseline] before the cast; baseline \
                  itself is a checked wire value"
    )]
    let mul = ((f64::from(base) * f64::from(-adj).exp2()).round() as u32)
        .clamp(1, base.saturating_mul(2).min(MAX_INTEROP_HF_MUL));
    HfMul::new(mul).unwrap_or(baseline)
}

/// Every `HfMul` [`DesiredQuantField::mul_for_footprint`] can produce for a
/// baseline: the half-octave lattice over the clamp range, deduplicated. The
/// quantizer cache is prebuilt over exactly this set.
#[must_use]
pub fn mul_lattice(baseline: HfMul, refine_only: bool) -> Vec<HfMul> {
    mul_lattice_for(baseline, refine_only, false)
}

/// As [`mul_lattice`], selecting the fine lattice: every integer from one
/// octave coarser (`baseline / 2`, at least 1) to one octave finer
/// (`2 * baseline`), or from the baseline up under `refine_only`.
#[must_use]
pub fn mul_lattice_for(baseline: HfMul, refine_only: bool, fine: bool) -> Vec<HfMul> {
    if fine {
        let base = baseline.get().min(MAX_INTEROP_HF_MUL);
        let lo = if refine_only { base } else { (base / 2).max(1) };
        let hi = base.saturating_mul(2).min(MAX_INTEROP_HF_MUL);
        return (lo..=hi).filter_map(|m| HfMul::new(m).ok()).collect();
    }
    let steps: &[f32] = if refine_only {
        &[-1.0, -0.5, 0.0]
    } else {
        &[-1.0, -0.5, 0.0, 0.5, 1.0]
    };
    let mut out: Vec<HfMul> = Vec::with_capacity(steps.len());
    for &adj in steps {
        let mul = mul_of(baseline, adj);
        if !out.contains(&mul) {
            out.push(mul);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::PreparedFrame;

    fn atlas_of(width: u32, height: u32, rgb: &[u8]) -> AnalysisAtlas {
        let frame = PreparedFrame::from_srgb8(width, height, rgb).expect("frame");
        AnalysisAtlas::analyze(&frame)
    }

    /// Left half flat, right half noisy.
    fn half_flat_half_noise(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let luma = if x < width / 2 {
                    128u8
                } else {
                    let hash = (x.wrapping_mul(0x9E37).wrapping_add(y.wrapping_mul(0x79B9)))
                        .wrapping_mul(0x85EB_CA6B);
                    u8::try_from(96 + ((hash >> 24) & 0x3F)).unwrap_or(128)
                };
                out.extend_from_slice(&[luma, luma, luma]);
            }
        }
        out
    }

    #[test]
    fn masking_points_coarse_at_noise_and_fine_at_flat() {
        let atlas = atlas_of(128, 64, &half_flat_half_noise(128, 64));
        let field = DesiredQuantField::from_atlas(&atlas, AqMode::Masking).expect("field");
        assert!(field.adj_at(1, 1) < 0.0, "flat side must go finer");
        assert!(field.adj_at(12, 1) > 0.0, "noisy side must go coarser");
    }

    #[test]
    fn uniform_is_the_exact_opposite_direction() {
        let atlas = atlas_of(128, 64, &half_flat_half_noise(128, 64));
        let masking = DesiredQuantField::from_atlas(&atlas, AqMode::Masking).expect("field");
        let uniform = DesiredQuantField::from_atlas(&atlas, AqMode::Uniform).expect("field");
        for (x, y) in [(1u32, 1u32), (12, 1), (6, 4)] {
            let (m, u) = (masking.adj_at(x, y), uniform.adj_at(x, y));
            assert!(
                (m + u).abs() < 1e-6,
                "adjustments must be sign-mirrored, got {m} and {u}"
            );
        }
    }

    #[test]
    fn off_yields_no_field_and_a_flat_frame_yields_a_neutral_one() {
        let atlas = atlas_of(64, 64, &vec![100u8; 64 * 64 * 3]);
        assert!(DesiredQuantField::from_atlas(&atlas, AqMode::Off).is_none());
        let field = DesiredQuantField::from_atlas(&atlas, AqMode::Masking).expect("field");
        let baseline = HfMul::new(2).expect("legal");
        for atom in [(0u32, 0u32), (3, 3), (7, 7)] {
            assert_eq!(
                field.mul_for_footprint(atom.0, atom.1, 1, 1, baseline, false),
                baseline,
                "a flat frame has no deviation, so every mul is the baseline"
            );
        }
    }

    #[test]
    fn the_factorization_rounds_to_the_integer_lattice_and_respects_the_cap() {
        let atlas = atlas_of(128, 64, &half_flat_half_noise(128, 64));
        let field = DesiredQuantField::from_atlas(&atlas, AqMode::Masking).expect("field");
        let baseline = HfMul::new(2).expect("legal");
        let fine = field.mul_for_footprint(1, 1, 1, 1, baseline, false);
        let coarse = field.mul_for_footprint(12, 1, 1, 1, baseline, false);
        // Larger `HfMul` is *finer* (I.2.1 divides by it): flat atoms go
        // above the baseline, coarsened noisy atoms below.
        assert!(fine.get() > baseline.get(), "flat atoms refine");
        assert!(coarse.get() < baseline.get(), "noisy atoms coarsen");
        assert!(fine.get() <= baseline.get() * 2, "refinement cap");
        // Refine-only caps the coarse side at the baseline and leaves
        // refinement alone.
        let capped = field.mul_for_footprint(12, 1, 1, 1, baseline, true);
        assert_eq!(capped, baseline);
        let still_fine = field.mul_for_footprint(1, 1, 1, 1, baseline, true);
        assert_eq!(still_fine, fine);
    }

    /// Making the perceptual constants tunable must not move the default.
    /// `AqTuning::default()` has to reproduce the hardcoded field exactly, or
    /// every existing lossy fingerprint silently changes.
    #[test]
    fn the_default_tuning_reproduces_the_hardcoded_field() {
        let atlas = atlas_of(128, 64, &half_flat_half_noise(128, 64));
        for mode in [AqMode::Masking, AqMode::Uniform] {
            let inherited = DesiredQuantField::from_atlas(&atlas, mode).expect("field");
            let tuned = DesiredQuantField::from_atlas_tuned(&atlas, mode, AqTuning::default())
                .expect("field");
            let grid = atlas.grid();
            for y in 0..grid.height {
                for x in 0..grid.width {
                    assert_eq!(
                        inherited.adj_at(x, y),
                        tuned.adj_at(x, y),
                        "{mode:?} atom ({x}, {y}) drifted when the constants became data"
                    );
                }
            }
        }
    }

    /// The knobs have to actually do something, and in the direction their
    /// names promise: more strength means a wider spread of adjustments.
    #[test]
    fn a_stronger_tuning_spreads_the_field_further() {
        let atlas = atlas_of(128, 64, &half_flat_half_noise(128, 64));
        // Clamp wide open, so this measures `strength` alone. At the shipped
        // clamp this fixture's flat/noise contrast saturates at any strength
        // worth testing, which would make the comparison vacuous.
        let spread = |strength: f32| {
            let field = DesiredQuantField::from_atlas_tuned(
                &atlas,
                AqMode::Masking,
                AqTuning {
                    strength,
                    clamp: 2.0,
                    ..AqTuning::default()
                },
            )
            .expect("field");
            let grid = atlas.grid();
            let mut lo = f32::MAX;
            let mut hi = f32::MIN;
            for y in 0..grid.height {
                for x in 0..grid.width {
                    let a = field.adj_at(x, y);
                    lo = lo.min(a);
                    hi = hi.max(a);
                }
            }
            hi - lo
        };
        assert!(
            spread(0.10) > spread(0.05),
            "doubling strength must widen the field: {} vs {}",
            spread(0.10),
            spread(0.05)
        );
        assert!(
            spread(0.0) == 0.0,
            "zero strength must give a neutral field, got {}",
            spread(0.0)
        );
    }

    /// Out-of-range knobs are clamped into what the `HfMul` lattice can carry
    /// rather than producing a field the wire cannot express.
    #[test]
    fn tuning_is_sanitised_into_the_representable_range() {
        let wild = AqTuning {
            strength: -5.0,
            clamp: 100.0,
            chroma_weight: f32::NAN,
            edge_contrast: -1.0,
        }
        .sanitised();
        assert_eq!(wild.strength, 0.0, "negative strength clamps to zero");
        assert_eq!(wild.clamp, 2.0, "clamp is capped at two octaves");
        assert_eq!(
            wild.chroma_weight, CHROMA_AQ_WEIGHT,
            "a NaN weight falls back to the default rather than poisoning the field"
        );
        assert_eq!(
            wild.edge_contrast, 0.0,
            "a negative dead zone clamps to zero"
        );
    }

    /// Phase Q3: the fine field keeps its continuous adjustment and lands on
    /// the sixteenth-octave lattice; the edge field refines only atoms whose
    /// activity clears the dead zone above their quietest neighbour.
    #[test]
    fn fine_fields_use_the_fine_lattice_and_edge_refine_never_coarsens() {
        let atlas = atlas_of(128, 64, &half_flat_half_noise(128, 64));
        let baseline = HfMul::new(FINE_BASELINE).expect("legal");
        let fine = DesiredQuantField::from_atlas(&atlas, AqMode::FineMasking).expect("field");
        assert!(fine.is_fine());
        let lattice = mul_lattice_for(baseline, false, true);
        assert_eq!(lattice.first().map(|m| m.get()), Some(FINE_BASELINE / 2));
        assert_eq!(lattice.last().map(|m| m.get()), Some(FINE_BASELINE * 2));
        let grid = atlas.grid();
        for y in 0..grid.height {
            for x in 0..grid.width {
                let mul = fine.mul_for_footprint(x, y, 1, 1, baseline, false);
                assert!(
                    lattice.contains(&mul),
                    "({x},{y}) left the lattice: {mul:?}"
                );
            }
        }
        // Flat side finer than the noisy side under masking.
        let flat = fine.mul_for_footprint(1, 1, 1, 1, baseline, false);
        let noisy = fine.mul_for_footprint(12, 1, 1, 1, baseline, false);
        assert!(flat.get() > noisy.get(), "flat {flat:?} vs noisy {noisy:?}");

        let edge = DesiredQuantField::from_atlas_tuned(
            &atlas,
            AqMode::EdgeRefine,
            AqTuning {
                strength: 0.2,
                edge_contrast: 1.0,
                ..AqTuning::default()
            },
        )
        .expect("field");
        for y in 0..grid.height {
            for x in 0..grid.width {
                assert!(
                    edge.mul_for_footprint(x, y, 1, 1, baseline, false).get() >= FINE_BASELINE,
                    "edge refine must never coarsen ({x},{y})"
                );
            }
        }
        // Deep inside the flat half nothing is an edge; the flat/noise border
        // column is.
        assert_eq!(
            edge.mul_for_footprint(1, 3, 1, 1, baseline, false),
            baseline
        );
        assert!(edge.mul_for_footprint(8, 3, 1, 1, baseline, false).get() > FINE_BASELINE);

        // EdgeMasked: refines the flat-bordered boundary (`x = 8`), coarsens
        // interior stochastic noise (`x = 12`), and stays neutral on uniform frames.
        let masked = DesiredQuantField::from_atlas(&atlas, AqMode::EdgeMasked).expect("field");
        assert!(masked.is_fine());
        let border_mul = masked.mul_for_footprint(8, 3, 1, 1, baseline, false);
        let interior_noise_mul = masked.mul_for_footprint(12, 3, 1, 1, baseline, false);
        assert!(
            border_mul.get() >= FINE_BASELINE,
            "EdgeMasked must never coarsen a flat-bordered edge ({border_mul:?})"
        );
        assert!(
            interior_noise_mul.get() < border_mul.get(),
            "EdgeMasked must quantize interior noise coarser than the edge ({interior_noise_mul:?} vs {border_mul:?})"
        );
        let flat_atlas = atlas_of(64, 64, &vec![128u8; 64 * 64 * 3]);
        let flat_masked =
            DesiredQuantField::from_atlas(&flat_atlas, AqMode::EdgeMasked).expect("field");
        assert!(
            flat_masked.is_neutral(),
            "a uniform frame must stay neutral under EdgeMasked"
        );
        // Mean-recentering keeps EdgeMasked's average octave shift near zero
        // so `global_scale` retains its calibrated meaning on mixed scenes.
        let mut adj_sum = 0.0f64;
        for y in 0..grid.height {
            for x in 0..grid.width {
                adj_sum += f64::from(masked.adj_at(x, y));
            }
        }
        let adj_mean = adj_sum / f64::from(grid.width * grid.height);
        assert!(
            adj_mean.abs() < 0.05,
            "EdgeMasked mean adjustment should be re-centered near 0, got {adj_mean}"
        );
    }
}
