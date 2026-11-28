//! Normative adaptive LF smoothing pass (ISO/IEC 18181-1 §I.5.2).
//!
//! Shared, direction-neutral math for the 3×3 data-gated LF smoothing pass.
//! Both `jpxl-decode` and `jpxl-plan-render` execute this exact function over
//! the assembled frame-wide 1/8-resolution LF planes whenever
//! `kSkipAdaptiveLFSmoothing` is not set.

use crate::error::{JpxlError, Result};

/// I.5.2 centre weight in `f32`.
pub const SMOOTH_CENTRE: f32 = 0.052_262_735;
/// I.5.2 cardinal-neighbour weight in `f32`.
pub const SMOOTH_EDGE: f32 = 0.203_451_4;
/// I.5.2 diagonal-neighbour weight in `f32`.
pub const SMOOTH_DIAG: f32 = 0.033_482_92;

#[inline]
fn sample_at(plane: &[f32], width: u32, x: u32, y: u32) -> f32 {
    plane
        .get(y as usize * width as usize + x as usize)
        .copied()
        .unwrap_or(0.0)
}

#[inline]
fn weighted_average(plane: &[f32], width: u32, x: u32, y: u32) -> f32 {
    let g = |dx: u32, dy: u32| sample_at(plane, width, x + dx - 1, y + dy - 1);
    SMOOTH_CENTRE * sample_at(plane, width, x, y)
        + SMOOTH_EDGE * (g(0, 1) + g(2, 1) + g(1, 0) + g(1, 2))
        + SMOOTH_DIAG * (g(0, 0) + g(2, 0) + g(0, 2) + g(2, 2))
}

/// Applies 18181-1 §I.5.2's adaptive LF smoothing pass to three frame-wide
/// CfL-corrected LF planes `[X, Y, B]` of dimensions `width × height` using
/// the dequantization multipliers `[m_x_dc, m_y_dc, m_b_dc]`.
///
/// The first and last row and column of the frame-wide LF image are left
/// unchanged per §I.5.2.
///
/// # Errors
///
/// Returns [`JpxlError::InvalidHeader`] if any plane's length disagrees with
/// `width * height`.
pub fn adaptive_smooth_lf(
    x: &[f32],
    y: &[f32],
    b: &[f32],
    width: u32,
    height: u32,
    multipliers: [f32; 3],
) -> Result<[Vec<f32>; 3]> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| JpxlError::InvalidHeader("LF plane dimensions overflow (I.5.2)".into()))?;
    if x.len() != expected || y.len() != expected || b.len() != expected {
        return Err(JpxlError::InvalidHeader(format!(
            "LF plane length mismatch for adaptive smoothing (I.5.2): expected {expected}"
        )));
    }

    let mut ox = x.to_vec();
    let mut oy = y.to_vec();
    let mut ob = b.to_vec();

    if width >= 3 && height >= 3 {
        let [mx, my, mb] = multipliers;
        for py in 1..height - 1 {
            for px in 1..width - 1 {
                let sx = sample_at(x, width, px, py);
                let sy = sample_at(y, width, px, py);
                let sb = sample_at(b, width, px, py);
                let wax = weighted_average(x, width, px, py);
                let way = weighted_average(y, width, px, py);
                let wab = weighted_average(b, width, px, py);
                let gap = 0.5f32
                    .max((wax - sx).abs() / mx)
                    .max((way - sy).abs() / my)
                    .max((wab - sb).abs() / mb);
                let factor = (3.0 - 4.0 * gap).max(0.0);
                let idx = py as usize * width as usize + px as usize;
                if let Some(slot) = ox.get_mut(idx) {
                    *slot = (wax - sx) * factor + sx;
                }
                if let Some(slot) = oy.get_mut(idx) {
                    *slot = (way - sy) * factor + sy;
                }
                if let Some(slot) = ob.get_mut(idx) {
                    *slot = (wab - sb) * factor + sb;
                }
            }
        }
    }

    Ok([ox, oy, ob])
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "unit-test 3x3 fixture has statically known length 9"
)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one_and_border_stays_unchanged() {
        let sum =
            f64::from(SMOOTH_CENTRE) + 4.0 * f64::from(SMOOTH_EDGE) + 4.0 * f64::from(SMOOTH_DIAG);
        assert!((sum - 1.0).abs() < 1e-6);

        let mut y = vec![0.0f32; 9];
        if let Some(centre) = y.get_mut(4) {
            *centre = 0.2;
        }
        let x = vec![0.0f32; 9];
        let b = vec![0.0f32; 9];
        let [_, oy, _] = adaptive_smooth_lf(&x, &y, &b, 3, 3, [1.0, 1.0, 1.0]).expect("smooths");
        assert!(oy[4] < 0.2 && oy[4] > 0.0);
        for idx in [0usize, 1, 2, 3, 5, 6, 7, 8] {
            assert_eq!(oy[idx], 0.0);
        }
    }
}
