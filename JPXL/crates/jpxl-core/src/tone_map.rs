//! HDR-to-display tone mapping for linear RGB planes.
//!
//! JPEG XL decodes HDR streams to display-referred linear RGB normalized so
//! `1.0` equals `metadata.tone_mapping.intensity_target` nits (ISO/IEC 18181-1
//! §E.3 / §L.2.2). When rendering onto a display whose peak luminance
//! `display_nits` is lower than `intensity_target`, highlights above the display
//! capability must be compressed smoothly without hue shifts or hard clipping.
//!
//! This module provides three clean-room tone-mapping curves:
//!
//! * [`ToneMapMethod::Rec2408`] — ITU-R BT.2408 Annex 5 PQ-domain cubic Hermite
//!   roll-off (with a smooth C¹ monotonic rational roll-off when a caller's
//!   `linear_below` knee sits above the cubic monotonicity limit).
//! * [`ToneMapMethod::Reinhard`] — extended Reinhard luminance compression with
//!   exact white-point mapping and optional linear pass-through knee.
//! * [`ToneMapMethod::Hable`] — John Hable's filmic shoulder/toe curve,
//!   normalized to map `intensity_target` to `1.0` with optional linear knee.

use crate::color::{NOMINAL_INTENSITY_TARGET, PQ_MAX_NITS, pq_eotf, pq_oetf};

/// CIE 1931 D65 sRGB / Rec.709 luminance weights (row 1 of `sRGB -> XYZ`).
const LUMA_R: f32 = 0.212_639;
const LUMA_G: f32 = 0.715_168_7;
const LUMA_B: f32 = 0.072_192_32;

/// Default display peak luminance in nits for [`DisplayToneMapOptions`].
const DEFAULT_DISPLAY_NITS: f32 = 250.0;

/// Tone-mapping operator selected for HDR-to-display compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneMapMethod {
    /// ITU-R BT.2408 Annex 5 PQ-domain Hermite roll-off.
    Rec2408,
    /// Extended Reinhard white-point luminance compression.
    Reinhard,
    /// Hable filmic S-curve normalized to the source peak luminance.
    Hable,
}

/// Target display configuration for [`tone_map_linear_rgb_planes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayToneMapOptions {
    /// Target display peak brightness in nits (`1.0` in the output buffer).
    pub display_nits: f32,
    /// Tone-mapping curve to apply when `src.intensity_target > display_nits`.
    pub method: ToneMapMethod,
    /// When `true`, tone-maps luminance and scales RGB uniformly (with soft
    /// highlight desaturation if any channel still exceeds `1.0`) to preserve
    /// hue. When `false`, applies the curve independently per channel.
    pub preserve_hue: bool,
}

impl Default for DisplayToneMapOptions {
    fn default() -> Self {
        Self {
            display_nits: DEFAULT_DISPLAY_NITS,
            method: ToneMapMethod::Rec2408,
            preserve_hue: true,
        }
    }
}

/// Source image tone-mapping metadata (mirrors ISO/IEC 18181-1 §E.3
/// `ToneMapping`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneMapParams {
    /// Upper bound on image intensity in nits; `1.0` in the input buffer.
    pub intensity_target: f32,
    /// Lower bound on image intensity in nits.
    pub min_nits: f32,
    /// When `true`, `linear_below` is a fraction of `dst.display_nits`;
    /// otherwise `linear_below` is an absolute luminance in nits.
    pub relative_to_max_display: bool,
    /// Luminance below which tone mapping preserves samples 1:1.
    pub linear_below: f32,
}

impl Default for ToneMapParams {
    fn default() -> Self {
        Self {
            intensity_target: NOMINAL_INTENSITY_TARGET,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
        }
    }
}

/// Precomputed per-frame state for evaluating the 1-D tone-mapping curve in
/// display-normalized linear units (`1.0 = dst.display_nits`).
#[derive(Debug, Clone, Copy)]
struct CurveState {
    method: ToneMapMethod,
    /// Target display peak luminance in nits.
    dst_nits: f32,
    /// Source peak luminance in display-normalized units (`src_nits / dst_nits`).
    l_max: f32,
    /// Source black floor in display-normalized units (`min_nits / dst_nits`).
    l_min: f32,
    /// Linear pass-through knee in display-normalized units (`[0.0, 0.99]`).
    knee_disp: f32,
    /// PQ-space parameters for `Rec2408`.
    pq_min_src: f64,
    pq_span_src: f64,
    pq_max_lum: f64,
    pq_ks: f64,
    pq_use_cubic: bool,
    /// Effective knee in display-normalized linear units for `Rec2408` fast
    /// pass-through.
    rec2408_knee_disp: f32,
}

impl CurveState {
    fn new(
        src_nits: f32,
        min_nits: f32,
        dst_nits: f32,
        knee_nits: f32,
        method: ToneMapMethod,
    ) -> Self {
        let l_max = src_nits / dst_nits;
        let l_min = min_nits / dst_nits;
        let knee_disp = (knee_nits / dst_nits).clamp(0.0, 0.99);

        let pq_min_src = f64::from(pq_oetf(min_nits / PQ_MAX_NITS));
        let pq_max_src = f64::from(pq_oetf(src_nits / PQ_MAX_NITS));
        let pq_max_dst = f64::from(pq_oetf(dst_nits / PQ_MAX_NITS));
        let pq_span_src = (pq_max_src - pq_min_src).max(1e-9);
        let pq_max_lum = ((pq_max_dst - pq_min_src) / pq_span_src).clamp(1e-6, 1.0);

        // ITU-R BT.2408 Annex 5 cubic Hermite is strictly monotonic iff
        // `ks <= 1.5 * max_lum - 0.5`.
        let cubic_limit = (1.5 * pq_max_lum - 0.5).max(0.0);
        let (pq_ks, pq_use_cubic) = if knee_nits > 0.0 {
            let pq_knee = f64::from(pq_oetf(knee_nits / PQ_MAX_NITS));
            let ks_req = ((pq_knee - pq_min_src) / pq_span_src).clamp(0.0, pq_max_lum * 0.99);
            (ks_req, ks_req <= cubic_limit)
        } else {
            (cubic_limit, true)
        };

        #[allow(
            clippy::cast_possible_truncation,
            reason = "intentional f64-to-f32 narrowing of positive knee luminance"
        )]
        let rec2408_knee_disp = if pq_ks > 0.0 {
            let pq_knee_eff = (pq_ks * pq_span_src + pq_min_src) as f32;
            (pq_eotf(pq_knee_eff) * PQ_MAX_NITS) / dst_nits
        } else {
            0.0
        };

        Self {
            method,
            dst_nits,
            l_max,
            l_min,
            knee_disp,
            pq_min_src,
            pq_span_src,
            pq_max_lum,
            pq_ks,
            pq_use_cubic,
            rec2408_knee_disp,
        }
    }

    /// Maps display-normalized luminance `l` (`1.0 = dst_nits`, peak
    /// `self.l_max = src_nits / dst_nits`) into `[0.0, 1.0]`.
    #[inline]
    fn eval(&self, l: f32) -> f32 {
        if l <= 0.0 || l.is_nan() || l <= self.l_min {
            return 0.0;
        }
        if l >= self.l_max {
            return 1.0;
        }
        match self.method {
            ToneMapMethod::Rec2408 => self.eval_rec2408(l),
            ToneMapMethod::Reinhard => self.eval_reinhard(l),
            ToneMapMethod::Hable => self.eval_hable(l),
        }
    }

    #[inline]
    fn eval_rec2408(&self, l: f32) -> f32 {
        if l <= self.rec2408_knee_disp {
            return l;
        }
        let nits = l * self.dst_nits;
        let pq_in = f64::from(pq_oetf(nits / PQ_MAX_NITS));
        let e1 = ((pq_in - self.pq_min_src) / self.pq_span_src).clamp(0.0, 1.0);
        let e2 = if e1 <= self.pq_ks {
            e1
        } else if self.pq_use_cubic {
            let span = (1.0 - self.pq_ks).max(1e-9);
            let t = ((e1 - self.pq_ks) / span).clamp(0.0, 1.0);
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            h00 * self.pq_ks + h10 * span + h01 * self.pq_max_lum
        } else {
            // Smooth C¹ monotonic rational roll-off from `(ks, ks)` (slope 1)
            // to `(1.0, max_lum)` for high `linear_below` knees where the
            // cubic Hermite spline would overshoot.
            let u = e1 - self.pq_ks;
            let w = (1.0 - self.pq_ks).max(1e-9);
            let h = (self.pq_max_lum - self.pq_ks).max(1e-9);
            self.pq_ks + (h * w * u) / (w * h + (w - h) * u)
        };

        #[allow(
            clippy::cast_possible_truncation,
            reason = "intentional f64-to-f32 narrowing of PQ signal"
        )]
        let pq_out = (e2 * self.pq_span_src + self.pq_min_src) as f32;
        let out_nits = pq_eotf(pq_out) * PQ_MAX_NITS;
        (out_nits / self.dst_nits).clamp(0.0, 1.0)
    }

    #[inline]
    fn eval_reinhard(&self, l: f32) -> f32 {
        let k = self.knee_disp;
        if l <= k {
            return l;
        }
        let h = (1.0 - k).max(1e-6);
        let w = (self.l_max - k).max(h);
        let x = (l - k) / h;
        let x_w = w / h;
        let mapped = (x * (1.0 + x / (x_w * x_w))) / (1.0 + x);
        (k + h * mapped).clamp(0.0, 1.0)
    }

    #[inline]
    fn eval_hable(&self, l: f32) -> f32 {
        let k = self.knee_disp;
        if l <= k {
            return l;
        }
        let h = (1.0 - k).max(1e-6);
        let w = (self.l_max - k).max(h);
        let x = (l - k) / h;
        let x_w = w / h;
        let denom = hable_partial(2.0 * x_w).max(1e-6);
        let mapped = hable_partial(2.0 * x) / denom;
        (k + h * mapped).clamp(0.0, 1.0)
    }
}

/// John Hable's filmic shoulder/toe curve shifted so `hable_partial(0.0) == 0.0`.
#[inline]
fn hable_partial(x: f32) -> f32 {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - (E / F)
}

/// Softly compresses negative (out-of-gamut) linear RGB components toward the
/// pixel's neutral luminance `[y, y, y]` along a constant-luminance,
/// hue-preserving line so `min(r, g, b) >= 0.0`.
#[inline]
fn soft_gamut_compress_negatives(r: f32, g: f32, b: f32, y: f32) -> [f32; 3] {
    let min_c = r.min(g).min(b);
    if min_c >= 0.0 {
        return [r, g, b];
    }
    let scale = y / (y - min_c);
    [
        (y + (r - y) * scale).max(0.0),
        (y + (g - y) * scale).max(0.0),
        (y + (b - y) * scale).max(0.0),
    ]
}

/// Softly desaturates channels exceeding `1.0` toward `[y_out, y_out, y_out]`
/// while preserving luminance `y_out` and hue.
#[inline]
fn soft_highlight_desaturate(r: f32, g: f32, b: f32, y_out: f32) -> [f32; 3] {
    let max_c = r.max(g).max(b);
    if max_c <= 1.0 {
        return [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
    }
    if y_out >= 1.0 {
        return [1.0, 1.0, 1.0];
    }
    let scale = (1.0 - y_out) / (max_c - y_out);
    [
        (y_out + (r - y_out) * scale).clamp(0.0, 1.0),
        (y_out + (g - y_out) * scale).clamp(0.0, 1.0),
        (y_out + (b - y_out) * scale).clamp(0.0, 1.0),
    ]
}

/// Sanitizes `(src_nits, min_nits, dst_nits, knee_nits)` against non-positive
/// or non-finite values.
fn sanitized_nits(src: ToneMapParams, dst: DisplayToneMapOptions) -> (f32, f32, f32, f32) {
    let src_nits = if src.intensity_target.is_finite() && src.intensity_target > 0.0 {
        src.intensity_target
    } else {
        NOMINAL_INTENSITY_TARGET
    };
    let dst_nits = if dst.display_nits.is_finite() && dst.display_nits > 0.0 {
        dst.display_nits
    } else {
        DEFAULT_DISPLAY_NITS
    };
    let min_nits = if src.min_nits.is_finite() && src.min_nits > 0.0 {
        src.min_nits.min(src_nits * 0.5)
    } else {
        0.0
    };
    let knee_nits = if src.linear_below.is_finite() && src.linear_below > 0.0 {
        let raw = if src.relative_to_max_display {
            src.linear_below * dst_nits
        } else {
            src.linear_below
        };
        raw.clamp(0.0, dst_nits * 0.99)
    } else {
        0.0
    };
    (src_nits, min_nits, dst_nits, knee_nits)
}

/// Tone-maps planar display-referred linear sRGB buffers in place for display
/// output.
///
/// * **Input**: display-referred linear RGB normalized so `1.0 =
///   src.intensity_target` nits (the standard JPEG XL convention).
/// * **Output**: display-referred linear RGB normalized so `1.0 =
///   dst.display_nits` nits, clamped to `[0.0, 1.0]`.
///
/// When `src.intensity_target <= dst.display_nits`, the source already fits
/// within the target display capability, so in-gamut `[0.0, 1.0]` values pass
/// through unchanged (while any negative out-of-gamut components receive soft
/// constant-luminance gamut compression and values are clamped to `[0.0, 1.0]`).
///
/// Processes `r.len().min(g.len()).min(b.len())` pixels.
pub fn tone_map_linear_rgb_planes(
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    src: ToneMapParams,
    dst: DisplayToneMapOptions,
) {
    debug_assert!(
        r.len() == g.len() && g.len() == b.len(),
        "planar tone mapping expects equally sized RGB planes"
    );
    let (src_nits, min_nits, dst_nits, knee_nits) = sanitized_nits(src, dst);

    if src_nits <= dst_nits {
        // Source peak already fits within the display: pass through in-gamut
        // pixels unchanged, softly compressing out-of-gamut negatives.
        for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
            let (rv, gv, bv) = (*rp, *gp, *bp);
            if rv >= 0.0 && gv >= 0.0 && bv >= 0.0 && rv <= 1.0 && gv <= 1.0 && bv <= 1.0 {
                continue;
            }
            let y = LUMA_R * rv + LUMA_G * gv + LUMA_B * bv;
            if y <= 0.0 || y.is_nan() {
                *rp = 0.0;
                *gp = 0.0;
                *bp = 0.0;
                continue;
            }
            let [cr, cg, cb] = soft_gamut_compress_negatives(rv, gv, bv, y);
            let [fr, fg, fb] = if dst.preserve_hue {
                soft_highlight_desaturate(cr, cg, cb, y.min(1.0))
            } else {
                [cr.clamp(0.0, 1.0), cg.clamp(0.0, 1.0), cb.clamp(0.0, 1.0)]
            };
            *rp = fr;
            *gp = fg;
            *bp = fb;
        }
        return;
    }

    let ratio = src_nits / dst_nits;
    let curve = CurveState::new(src_nits, min_nits, dst_nits, knee_nits, dst.method);

    for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
        let dr = *rp * ratio;
        let dg = *gp * ratio;
        let db = *bp * ratio;
        let y = LUMA_R * dr + LUMA_G * dg + LUMA_B * db;
        if y <= 0.0 || y.is_nan() {
            *rp = 0.0;
            *gp = 0.0;
            *bp = 0.0;
            continue;
        }
        let [cr, cg, cb] = soft_gamut_compress_negatives(dr, dg, db, y);
        let [fr, fg, fb] = if dst.preserve_hue {
            let y_out = curve.eval(y);
            let scale = y_out / y;
            soft_highlight_desaturate(cr * scale, cg * scale, cb * scale, y_out)
        } else {
            [
                curve.eval(cr).clamp(0.0, 1.0),
                curve.eval(cg).clamp(0.0, 1.0),
                curve.eval(cb).clamp(0.0, 1.0),
            ]
        };
        *rp = fr;
        *gp = fg;
        *bp = fb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const METHODS: [ToneMapMethod; 3] = [
        ToneMapMethod::Rec2408,
        ToneMapMethod::Reinhard,
        ToneMapMethod::Hable,
    ];

    fn map_grey(v: f32, src: ToneMapParams, dst: DisplayToneMapOptions) -> f32 {
        let mut r = [v];
        let mut g = [v];
        let mut b = [v];
        tone_map_linear_rgb_planes(&mut r, &mut g, &mut b, src, dst);
        assert!((r[0] - g[0]).abs() < 1e-6 && (g[0] - b[0]).abs() < 1e-6);
        r[0]
    }

    #[test]
    fn defaults_match_specification() {
        let dst = DisplayToneMapOptions::default();
        assert_eq!(dst.display_nits, 250.0);
        assert_eq!(dst.method, ToneMapMethod::Rec2408);
        assert!(dst.preserve_hue);

        let src = ToneMapParams::default();
        assert_eq!(src.intensity_target, 255.0);
        assert_eq!(src.min_nits, 0.0);
        assert!(!src.relative_to_max_display);
        assert_eq!(src.linear_below, 0.0);
    }

    #[test]
    fn black_and_white_endpoints_are_preserved_for_all_methods() {
        let src = ToneMapParams {
            intensity_target: 1000.0,
            ..ToneMapParams::default()
        };
        for method in METHODS {
            for preserve_hue in [true, false] {
                let dst = DisplayToneMapOptions {
                    display_nits: 250.0,
                    method,
                    preserve_hue,
                };
                assert_eq!(map_grey(0.0, src, dst), 0.0, "{method:?} black");
                let white = map_grey(1.0, src, dst);
                assert!(
                    (white - 1.0).abs() < 1e-5,
                    "{method:?} preserve_hue={preserve_hue} white = {white}"
                );
            }
        }
    }

    #[test]
    fn all_methods_are_monotonically_non_decreasing() {
        for knee in [0.0f32, 100.0, 200.0] {
            let src = ToneMapParams {
                intensity_target: 4000.0,
                min_nits: 0.0,
                relative_to_max_display: false,
                linear_below: knee,
            };
            for method in METHODS {
                let dst = DisplayToneMapOptions {
                    display_nits: 250.0,
                    method,
                    preserve_hue: true,
                };
                let mut prev = -1.0f32;
                for i in 0..=400u32 {
                    #[allow(clippy::cast_precision_loss)]
                    let v = i as f32 / 400.0;
                    let y = map_grey(v, src, dst);
                    assert!(
                        (0.0..=1.0).contains(&y),
                        "{method:?} knee={knee} v={v}: out of [0,1] ({y})"
                    );
                    assert!(
                        y + 1e-6 >= prev,
                        "{method:?} knee={knee} v={v}: non-monotonic {prev} -> {y}"
                    );
                    prev = y;
                }
            }
        }
    }

    #[test]
    fn linear_below_knee_is_preserved_both_absolute_and_relative() {
        // 1000-nit source onto 250-nit display: 100 nits is input 0.1 and
        // expected display output 100 / 250 = 0.4.
        let abs_src = ToneMapParams {
            intensity_target: 1000.0,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 125.0,
        };
        let rel_src = ToneMapParams {
            intensity_target: 1000.0,
            min_nits: 0.0,
            relative_to_max_display: true,
            linear_below: 0.5, // 0.5 * 250 = 125 nits
        };

        for method in METHODS {
            let dst = DisplayToneMapOptions {
                display_nits: 250.0,
                method,
                preserve_hue: true,
            };
            for src in [abs_src, rel_src] {
                for nits in [10.0f32, 50.0, 100.0, 125.0] {
                    let input = nits / 1000.0;
                    let want = nits / 250.0;
                    let got = map_grey(input, src, dst);
                    assert!(
                        (got - want).abs() < 1e-5,
                        "{method:?} rel={} at {nits} nits: want {want}, got {got}",
                        src.relative_to_max_display
                    );
                }
            }
        }
    }

    #[test]
    fn pass_through_when_intensity_target_fits_display() {
        for &(src_nits, dst_nits) in &[(250.0f32, 250.0f32), (200.0, 250.0), (100.0, 300.0)] {
            let src = ToneMapParams {
                intensity_target: src_nits,
                ..ToneMapParams::default()
            };
            let dst = DisplayToneMapOptions {
                display_nits: dst_nits,
                method: ToneMapMethod::Rec2408,
                preserve_hue: true,
            };
            let mut r = [0.0, 0.25, 0.5, 0.9, 1.0];
            let mut g = [0.0, 0.10, 0.6, 0.3, 1.0];
            let mut b = [0.0, 0.80, 0.2, 0.7, 1.0];
            let (orig_r, orig_g, orig_b) = (r, g, b);
            tone_map_linear_rgb_planes(&mut r, &mut g, &mut b, src, dst);
            assert_eq!(r, orig_r, "R pass-through ({src_nits} -> {dst_nits})");
            assert_eq!(g, orig_g, "G pass-through ({src_nits} -> {dst_nits})");
            assert_eq!(b, orig_b, "B pass-through ({src_nits} -> {dst_nits})");
        }
    }

    #[test]
    fn preserve_hue_maintains_channel_ratios_and_softly_compresses_negatives() {
        let src = ToneMapParams {
            intensity_target: 1000.0,
            ..ToneMapParams::default()
        };
        let dst = DisplayToneMapOptions {
            display_nits: 250.0,
            method: ToneMapMethod::Rec2408,
            preserve_hue: true,
        };

        // In-gamut saturated orange that stays under 1.0 after luminance scaling.
        let mut r = [0.20];
        let mut g = [0.10];
        let mut b = [0.05];
        tone_map_linear_rgb_planes(&mut r, &mut g, &mut b, src, dst);
        assert!((r[0] / g[0] - 2.0).abs() < 1e-5, "R:G ratio drifted");
        assert!((g[0] / b[0] - 2.0).abs() < 1e-5, "G:B ratio drifted");

        // Out-of-gamut negative channel (such as BT.2020 pure green -> sRGB).
        let bt2020_green_in_srgb =
            crate::color::apply_3x3_matrix(&crate::color::BT2020_TO_SRGB, [0.0, 0.15, 0.0]);
        assert!(bt2020_green_in_srgb[0] < 0.0);
        let mut r = [bt2020_green_in_srgb[0]];
        let mut g = [bt2020_green_in_srgb[1]];
        let mut b = [bt2020_green_in_srgb[2]];
        tone_map_linear_rgb_planes(&mut r, &mut g, &mut b, src, dst);
        assert!(r[0] >= 0.0 && r[0] <= 1.0);
        assert!(g[0] > r[0] && g[0] <= 1.0);
        assert!(b[0] >= 0.0 && b[0] <= 1.0);
    }
}
