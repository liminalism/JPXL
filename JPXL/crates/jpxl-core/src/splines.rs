//! Centripetal Catmull-Rom splines representation and K.4.2 rendering
//! (ISO/IEC 18181-1 §K.4).

use crate::error::{JpxlError, Result};

/// Number of quantized DCT32 coefficients per spline parameter (`X, Y, B, Sigma`).
pub const SPLINE_DCT_LEN: usize = 32;

/// Number of entropy contexts in §K.4.1's splines stream.
pub const NUM_SPLINE_CONTEXTS: usize = 6;

/// One spline curve (`K.4.1`): integer control points and 4 × 32 quantized DCT
/// series (`[X, Y, B, Sigma]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spline {
    /// Control points `(x, y)` in upsampled frame coordinates (`len >= 1`, no
    /// two consecutive points identical).
    pub control_points: Vec<(i64, i64)>,
    /// Quantized DCT32 coefficients in wire order: `[X, Y, B, Sigma]`.
    pub q_dct: [[i32; SPLINE_DCT_LEN]; 4],
}

/// Frame-wide `Splines` bundle (`K.4.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SplinesBundle {
    /// Global spline quantization adjustment (`qa`).
    pub quant_adjust: i32,
    /// Ordered list of splines rendered via pixel-by-pixel addition (`K.4.2`).
    pub splines: Vec<Spline>,
}

impl SplinesBundle {
    /// Whether no splines are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.splines.is_empty()
    }
}

/// §K.4.1's `qa` quantization scale factor from `quant_adjust`.
#[must_use]
pub fn quant_adjust_factor(quant_adjust: i32) -> f32 {
    #[allow(clippy::cast_precision_loss, reason = "bounded i32 parameter")]
    let q = quant_adjust as f32;
    if quant_adjust >= 0 {
        1.0 + q / 8.0
    } else {
        1.0 / (1.0 - q / 8.0)
    }
}

/// §K.4.1 dequantization and CfL recorrelation of `[X, Y, B, Sigma]` DCT32 vectors.
#[must_use]
pub fn dequantize_spline_dct(
    q_dct: &[[i32; SPLINE_DCT_LEN]; 4],
    quant_adjust: i32,
    base_correlation_x: f32,
    base_correlation_b: f32,
) -> [[f32; SPLINE_DCT_LEN]; 4] {
    let qa = quant_adjust_factor(quant_adjust);
    let mut out = [[0.0f32; SPLINE_DCT_LEN]; 4];
    let [qx_arr, qy_arr, qb_arr, qs_arr] = q_dct;
    let [out_x, out_y, out_b, out_s] = &mut out;
    for i in 0..SPLINE_DCT_LEN {
        #[allow(clippy::cast_precision_loss, reason = "quantized i32 fits f32")]
        let (qx, qy, qb, qs) = (
            qx_arr.get(i).copied().unwrap_or(0) as f32,
            qy_arr.get(i).copied().unwrap_or(0) as f32,
            qb_arr.get(i).copied().unwrap_or(0) as f32,
            qs_arr.get(i).copied().unwrap_or(0) as f32,
        );
        let dct_y = qy * 0.075 / qa;
        let dct_x = qx * 0.0042 / qa + base_correlation_x * dct_y;
        let dct_b = qb * 0.07 / qa + base_correlation_b * dct_y;
        let dct_sigma = qs * 0.3333 / qa;
        if let Some(slot) = out_x.get_mut(i) {
            *slot = dct_x;
        }
        if let Some(slot) = out_y.get_mut(i) {
            *slot = dct_y;
        }
        if let Some(slot) = out_b.get_mut(i) {
            *slot = dct_b;
        }
        if let Some(slot) = out_s.get_mut(i) {
            *slot = dct_sigma;
        }
    }
    out
}

/// §K.4.2 `ContinuousIDCT(dct, t)` for `t in [0, 31]`.
#[must_use]
pub fn continuous_idct(dct: &[f32; SPLINE_DCT_LEN], t: f32) -> f32 {
    let mut sum = dct[0];
    let sqrt2 = core::f32::consts::SQRT_2;
    let pi_over_32 = core::f32::consts::PI / 32.0;
    let shifted = t + 0.5;
    for (k, &coeff) in dct.iter().enumerate().skip(1) {
        if coeff != 0.0 {
            #[allow(clippy::cast_precision_loss, reason = "k < 32")]
            let kf = k as f32;
            sum += sqrt2 * coeff * (kf * pi_over_32 * shifted).cos();
        }
    }
    sum
}

/// Accurate software IEEE `f32` error function `erf(x)` (Abramowitz & Stegun 7.1.26,
/// peak error `< 1.5e-7`, deterministic across all platforms without `libm` FFI).
#[must_use]
#[allow(
    clippy::excessive_precision,
    reason = "Abramowitz & Stegun 7.1.26 polynomial coefficients"
)]
pub fn erf_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    if ax >= 4.0 {
        return sign;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

#[derive(Clone, Copy)]
struct Pt {
    x: f32,
    y: f32,
}

impl Pt {
    fn add(self, other: Self) -> Self {
        Self {
            x: self.x + other.x,
            y: self.y + other.y,
        }
    }

    fn sub(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
        }
    }

    fn scale(self, s: f32) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
        }
    }

    fn mirror(center: Self, point: Self) -> Self {
        center.add(center.sub(point))
    }
}

/// Renders all splines in `bundle` onto pre-CT `[X, Y, B]` planes (`width x height`)
/// via §K.4.2 pixel-by-pixel addition.
///
/// # Errors
///
/// [`JpxlError::InvalidHeader`] if a spline has zero control points or two
/// identical consecutive control points.
pub fn apply_splines_xyb(
    planes: &mut [Vec<f32>; 3],
    width: u32,
    height: u32,
    bundle: &SplinesBundle,
    base_correlation_x: f32,
    base_correlation_b: f32,
) -> Result<()> {
    if bundle.splines.is_empty() || width == 0 || height == 0 {
        return Ok(());
    }
    let w_usize = usize::try_from(width).unwrap_or(0);
    let expected = w_usize.saturating_mul(usize::try_from(height).unwrap_or(0));
    if planes.iter().any(|p| p.len() != expected) {
        return Err(JpxlError::InvalidHeader(
            "apply_splines_xyb plane length mismatch".into(),
        ));
    }

    let half_diag: f32 = (0.125f32).sqrt(); // sqrt(1 / 8)

    for spline in &bundle.splines {
        if spline.control_points.is_empty() {
            return Err(JpxlError::InvalidHeader(
                "spline has zero control points".into(),
            ));
        }
        for pair in spline.control_points.windows(2) {
            if pair.first() == pair.get(1) {
                return Err(JpxlError::InvalidHeader(
                    "spline has identical consecutive control points".into(),
                ));
            }
        }

        let dct = dequantize_spline_dct(
            &spline.q_dct,
            bundle.quant_adjust,
            base_correlation_x,
            base_correlation_b,
        );

        #[allow(clippy::cast_precision_loss, reason = "spline coordinates fit f32")]
        let s_pts: Vec<Pt> = spline
            .control_points
            .iter()
            .map(|&(x, y)| Pt {
                x: x as f32,
                y: y as f32,
            })
            .collect();

        // 1. Centripetal Catmull-Rom 16x upsampling (K.4.2).
        let mut upsampled: Vec<Pt> = Vec::new();
        if s_pts.len() == 1 {
            if let Some(&p0) = s_pts.first() {
                upsampled.push(p0);
            }
        } else {
            let mut extended = Vec::with_capacity(s_pts.len() + 2);
            if let (Some(&s0), Some(&s1)) = (s_pts.first(), s_pts.get(1)) {
                extended.push(Pt::mirror(s0, s1));
            }
            extended.extend_from_slice(&s_pts);
            if let (Some(&sn1), Some(&sn2)) =
                (s_pts.last(), s_pts.get(s_pts.len().saturating_sub(2)))
            {
                extended.push(Pt::mirror(sn1, sn2));
            }
            let segs = extended.len().saturating_sub(3);
            for i in 0..segs {
                let (Some(&p0), Some(&p1), Some(&p2), Some(&p3)) = (
                    extended.get(i),
                    extended.get(i + 1),
                    extended.get(i + 2),
                    extended.get(i + 3),
                ) else {
                    continue;
                };
                upsampled.push(p1);
                let chord = |u: Pt, v: Pt| -> f32 {
                    let d = v.sub(u);
                    (d.x * d.x + d.y * d.y).sqrt().sqrt()
                };
                let t0 = 0.0f32;
                let t1 = t0 + chord(p0, p1);
                let t2 = t1 + chord(p1, p2);
                let t3 = t2 + chord(p2, p3);
                let dt12 = (t2 - t1).max(1e-12);
                let lerp = |u: Pt, v: Pt, tu: f32, tv: f32, knot: f32| -> Pt {
                    let denom = tv - tu;
                    if denom.abs() <= 1e-12 {
                        u
                    } else {
                        u.add(v.sub(u).scale((knot - tu) / denom))
                    }
                };
                for step in 1..16u32 {
                    #[allow(clippy::cast_precision_loss, reason = "step < 16")]
                    let knot = t1 + (step as f32 / 16.0) * (t2 - t1);
                    let a0 = lerp(p0, p1, t0, t1, knot);
                    let a1 = lerp(p1, p2, t1, t2, knot);
                    let a2 = lerp(p2, p3, t2, t3, knot);
                    let b0 = lerp(a0, a1, t0, t2, knot);
                    let b1 = lerp(a1, a2, t1, t3, knot);
                    upsampled.push(b0.add(b1.sub(b0).scale((knot - t1) / dt12)));
                }
            }
            if let Some(&last) = s_pts.last() {
                upsampled.push(last);
            }
        }

        // 2. Unit arc-length resampling (`all_samples` in K.4.2).
        let Some(&first_pt) = upsampled.first() else {
            continue;
        };
        let mut current = first_pt;
        let mut next = 0usize;
        let mut all_samples: Vec<(Pt, f32)> = vec![(current, 1.0)];
        while next < upsampled.len() {
            let mut previous = current;
            let mut arclen = 0.0f32;
            loop {
                let Some(&target_pt) = upsampled.get(next) else {
                    all_samples.push((previous, arclen));
                    break;
                };
                let delta = target_pt.sub(previous);
                let dist = (delta.x * delta.x + delta.y * delta.y).sqrt();
                if arclen + dist >= 1.0 {
                    let frac = (1.0 - arclen) / dist.max(1e-12);
                    current = previous.add(delta.scale(frac));
                    all_samples.push((current, 1.0));
                    break;
                }
                arclen += dist;
                previous = target_pt;
                next += 1;
            }
        }

        #[allow(clippy::cast_precision_loss, reason = "sample count fits f32")]
        let total_arclen =
            (all_samples.len() as isize - 2) as f32 + all_samples.last().map_or(0.0, |&(_, d)| d);

        // 3. Isotropic Gaussian `erf` splatting over a tight support box.
        let [dct_x, dct_y, dct_b, dct_sigma] = &dct;
        for (i, &(pt, d)) in all_samples.iter().enumerate() {
            if d <= 0.0 {
                continue;
            }
            #[allow(clippy::cast_precision_loss, reason = "sample index fits f32")]
            let arc_from_start = if total_arclen <= 1e-6 {
                0.0
            } else {
                (i as f32 / total_arclen).clamp(0.0, 1.0)
            };
            let t_param = 31.0 * arc_from_start;
            let sigma = continuous_idct(dct_sigma, t_param);
            if sigma <= 1e-5 || !sigma.is_finite() {
                continue;
            }
            let vals = [
                continuous_idct(dct_x, t_param),
                continuous_idct(dct_y, t_param),
                continuous_idct(dct_b, t_param),
            ];
            if vals[0] == 0.0 && vals[1] == 0.0 && vals[2] == 0.0 {
                continue;
            }
            // Beyond `distance > 2 * (4.5 * sigma + half_diag)`, `erf` difference
            // is < 1e-9, matching K.4.2 NOTE's bounded-box reduction.
            let radius = (9.0 * sigma + 2.0).ceil().min(256.0);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to [0, width/height]"
            )]
            let (x_lo, x_hi, y_lo, y_hi) = (
                (pt.x - radius).floor().max(0.0) as u32,
                ((pt.x + radius).ceil().max(0.0) as u32)
                    .saturating_add(1)
                    .min(width),
                (pt.y - radius).floor().max(0.0) as u32,
                ((pt.y + radius).ceil().max(0.0) as u32)
                    .saturating_add(1)
                    .min(height),
            );
            let inv_sigma = 1.0 / sigma;
            let base_scale = 0.25 * d * sigma;
            for y in y_lo..y_hi {
                #[allow(clippy::cast_precision_loss, reason = "image coord fits f32")]
                let dy = y as f32 - pt.y;
                let row_off = (y as usize) * w_usize;
                for x in x_lo..x_hi {
                    #[allow(clippy::cast_precision_loss, reason = "image coord fits f32")]
                    let dx = x as f32 - pt.x;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let half_d = 0.5 * dist;
                    let factor = erf_f32((half_d + half_diag) * inv_sigma)
                        - erf_f32((half_d - half_diag) * inv_sigma);
                    let w = base_scale * factor * factor;
                    if w == 0.0 {
                        continue;
                    }
                    let idx = row_off + (x as usize);
                    for (c, &v) in vals.iter().enumerate() {
                        if let Some(slot) = planes.get_mut(c).and_then(|p| p.get_mut(idx)) {
                            *slot += v * w;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn horizontal_spline_deposits_positive_luma_along_its_path() {
        let mut planes = [
            vec![0.0f32; 32 * 32],
            vec![0.0f32; 32 * 32],
            vec![0.0f32; 32 * 32],
        ];
        let mut q_dct = [[0i32; 32]; 4];
        q_dct[1][0] = 8; // positive Y
        q_dct[3][0] = 4; // sigma ~ 1.33 px
        let bundle = SplinesBundle {
            quant_adjust: 0,
            splines: vec![Spline {
                control_points: vec![(4, 16), (27, 16)],
                q_dct,
            }],
        };
        apply_splines_xyb(&mut planes, 32, 32, &bundle, 0.0, 1.0).expect("render");
        let on_line = planes[1][16 * 32 + 16];
        let far_off = planes[1][2 * 32 + 16];
        assert!(on_line > 0.1, "expected positive luma on spline: {on_line}");
        assert_eq!(far_off, 0.0, "far pixel untouched");
        // Default base_correlation_b == 1.0 mirrors Y into B!
        assert!((planes[2][16 * 32 + 16] - on_line).abs() < 1e-5);
    }
}
