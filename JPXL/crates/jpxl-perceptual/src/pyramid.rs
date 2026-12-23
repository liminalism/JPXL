//! The 2:1 box-filter pyramid the metric evaluates its maps on.
//!
//! SSIMULACRA2 downscales in **linear RGB**, before the opponent transform,
//! by averaging each 2×2 block; the last row and column are clamped (edge
//! replicated) when a dimension is odd. Halving continues while the scale
//! being halved is at least [`crate::MIN_DIMENSION`] in both dimensions, so
//! the last scale evaluated may be smaller than that floor.

/// Output dimension of one 2:1 step.
pub(crate) const fn half(dim: usize) -> usize {
    dim.div_ceil(2)
}

/// Averages each 2×2 block of `input` (`in_w × in_h`) into `output`
/// (`half(in_w) × half(in_h)`), replicating the last row/column for odd sizes.
///
/// The four samples are summed in raster order (top-left, top-right,
/// bottom-left, bottom-right) and scaled by exactly `0.25`.
pub(crate) fn downscale_by_2(input: &[f32], in_w: usize, in_h: usize, output: &mut [f32]) {
    let out_w = half(in_w);
    let out_h = half(in_h);
    debug_assert_eq!(input.len(), in_w * in_h);
    debug_assert_eq!(output.len(), out_w * out_h);
    if in_w == 0 || in_h == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2() {
        // SAFETY: AVX2 support has just been confirmed by `has_avx2`.
        #[allow(unsafe_code)]
        unsafe {
            downscale_by_2_avx2(input, in_w, in_h, output);
        }
        return;
    }
    downscale_by_2_scalar(input, in_w, in_h, output);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    reason = "AVX2 8-wide 2x2 box filter in exact left-to-right IEEE-754 order"
)]
unsafe fn downscale_by_2_avx2(input: &[f32], in_w: usize, in_h: usize, output: &mut [f32]) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_permute4x64_pd, _mm256_set1_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
    };

    let out_w = half(in_w);
    let out_h = half(in_h);
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    let vec_out_w = (in_w / 16) * 8;
    let quarter = _mm256_set1_ps(0.25);

    for (oy, out_row) in output.chunks_exact_mut(out_w).enumerate().take(out_h) {
        let y0 = (oy * 2).min(last_y);
        let y1 = (oy * 2 + 1).min(last_y);
        let row0 = input.get(y0 * in_w..y0 * in_w + in_w).unwrap_or(&[]);
        let row1 = input.get(y1 * in_w..y1 * in_w + in_w).unwrap_or(&[]);
        let mut ox = 0usize;
        if row0.len() >= vec_out_w * 2 && row1.len() >= vec_out_w * 2 {
            while ox < vec_out_w {
                let x = ox * 2;
                // SAFETY: `x + 16 <= vec_out_w * 2 <= row0.len(), row1.len()` and `ox + 8 <= out_row.len()`.
                unsafe {
                    let r0_lo = _mm256_loadu_ps(row0.as_ptr().add(x));
                    let r0_hi = _mm256_loadu_ps(row0.as_ptr().add(x + 8));
                    let r1_lo = _mm256_loadu_ps(row1.as_ptr().add(x));
                    let r1_hi = _mm256_loadu_ps(row1.as_ptr().add(x + 8));

                    let a = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                        _mm256_shuffle_ps::<0x88>(r0_lo, r0_hi),
                    )));
                    let b = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                        _mm256_shuffle_ps::<0xDD>(r0_lo, r0_hi),
                    )));
                    let c = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                        _mm256_shuffle_ps::<0x88>(r1_lo, r1_hi),
                    )));
                    let d = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                        _mm256_shuffle_ps::<0xDD>(r1_lo, r1_hi),
                    )));
                    let sum = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a, b), c), d);
                    _mm256_storeu_ps(out_row.as_mut_ptr().add(ox), _mm256_mul_ps(sum, quarter));
                }
                ox += 8;
            }
        }
        for (tail_i, out) in out_row
            .get_mut(ox..)
            .unwrap_or(&mut [])
            .iter_mut()
            .enumerate()
        {
            let cur_ox = ox + tail_i;
            let x0 = (cur_ox * 2).min(last_x);
            let x1 = (cur_ox * 2 + 1).min(last_x);
            let a = row0.get(x0).copied().unwrap_or(0.0);
            let b = row0.get(x1).copied().unwrap_or(0.0);
            let c = row1.get(x0).copied().unwrap_or(0.0);
            let d = row1.get(x1).copied().unwrap_or(0.0);
            *out = (a + b + c + d) * 0.25;
        }
    }
}

fn downscale_by_2_scalar(input: &[f32], in_w: usize, in_h: usize, output: &mut [f32]) {
    let out_w = half(in_w);
    let out_h = half(in_h);
    let last_x = in_w - 1;
    let last_y = in_h - 1;
    for (oy, out_row) in output.chunks_exact_mut(out_w).enumerate().take(out_h) {
        let y0 = (oy * 2).min(last_y);
        let y1 = (oy * 2 + 1).min(last_y);
        let row0 = input.get(y0 * in_w..y0 * in_w + in_w).unwrap_or(&[]);
        let row1 = input.get(y1 * in_w..y1 * in_w + in_w).unwrap_or(&[]);
        for (ox, out) in out_row.iter_mut().enumerate() {
            let x0 = (ox * 2).min(last_x);
            let x1 = (ox * 2 + 1).min(last_x);
            let a = row0.get(x0).copied().unwrap_or(0.0);
            let b = row0.get(x1).copied().unwrap_or(0.0);
            let c = row1.get(x0).copied().unwrap_or(0.0);
            let d = row1.get(x1).copied().unwrap_or(0.0);
            *out = (a + b + c + d) * 0.25;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_sizes_replicate_the_last_row_and_column() {
        // 3×3 ramp; the bottom-right output averages the corner four times.
        let input: Vec<f32> = (0..9).map(|v| v as f32).collect();
        let mut out = vec![0.0; 4];
        downscale_by_2(&input, 3, 3, &mut out);
        assert_eq!(
            out,
            vec![
                (0.0 + 1.0 + 3.0 + 4.0) / 4.0,
                (2.0 + 2.0 + 5.0 + 5.0) / 4.0,
                (6.0 + 7.0 + 6.0 + 7.0) / 4.0,
                8.0
            ]
        );
    }
}
