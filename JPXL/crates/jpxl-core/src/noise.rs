//! Film-grain-style noise synthesis and K.5.2 XYB modulation (ISO/IEC 18181-1 §K.5).

use crate::error::{JpxlError, Result};
use crate::upsampling::mirror_coord;

/// Eight intensity-indexed noise synthesis LUT entries (`K.5.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseParams {
    /// Values in `[0.0, 1023.0 / 1024.0]`, quantized on wire as `u(10) / 1024.0`.
    pub lut: [f32; 8],
}

impl Default for NoiseParams {
    fn default() -> Self {
        Self { lut: [0.0; 8] }
    }
}

impl NoiseParams {
    /// Builds [`NoiseParams`] from eight 10-bit wire integers (`0..=1023`).
    #[must_use]
    pub fn from_u10_lut(raw: [u16; 8]) -> Self {
        let mut lut = [0.0f32; 8];
        for (dst, &v) in lut.iter_mut().zip(&raw) {
            let clamped = v.min(1023);
            *dst = f32::from(clamped) * (1.0 / 1024.0);
        }
        Self { lut }
    }

    /// Quantizes `lut` to 10-bit wire integers (`0..=1023`).
    #[must_use]
    pub fn to_u10_lut(&self) -> [u16; 8] {
        let mut out = [0u16; 8];
        for (dst, &v) in out.iter_mut().zip(&self.lut) {
            let scaled = (v * 1024.0).round().clamp(0.0, 1023.0);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to [0.0, 1023.0]"
            )]
            {
                *dst = scaled as u16;
            }
        }
        out
    }

    /// Returns the exact dequantized [`NoiseParams`] a decoder reconstructs from [`Self::to_u10_lut`].
    #[must_use]
    pub fn quantized(&self) -> Self {
        Self::from_u10_lut(self.to_u10_lut())
    }

    /// Whether every quantized wire LUT entry is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.to_u10_lut().iter().all(|&v| v == 0)
    }
}

/// §K.5.2 `SplitMix64` state mixer.
#[must_use]
pub const fn split_mix_64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// §K.5.2 8-lane `XorShift128Plus` generator producing 16 `f32` samples per step.
#[derive(Debug, Clone)]
pub struct XorShift128Plus8 {
    s0: [u64; 8],
    s1: [u64; 8],
}

impl XorShift128Plus8 {
    /// Seeds the 8-lane state from `(seed0, seed1)` per §K.5.2.
    #[must_use]
    pub fn new(seed0: u64, seed1: u64) -> Self {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut s0 = [0u64; 8];
        let mut s1 = [0u64; 8];
        let mut prev0 = split_mix_64(seed0.wrapping_add(GOLDEN));
        let mut prev1 = split_mix_64(seed1.wrapping_add(GOLDEN));
        for (idx, (dst0, dst1)) in s0.iter_mut().zip(&mut s1).enumerate() {
            if idx > 0 {
                prev0 = split_mix_64(prev0);
                prev1 = split_mix_64(prev1);
            }
            *dst0 = prev0;
            *dst1 = prev1;
        }
        Self { s0, s1 }
    }

    /// Generates one 16-sample batch of raw uniform `[1.0, 2.0)` floats.
    pub fn next_batch_f32(&mut self, out: &mut [f32; 16]) {
        for ((s0_slot, s1_slot), pair) in self
            .s0
            .iter_mut()
            .zip(&mut self.s1)
            .zip(out.chunks_exact_mut(2))
        {
            let mut s1_ = *s0_slot;
            let s0_ = *s1_slot;
            let batch = s0_.wrapping_add(s1_);
            *s0_slot = s0_;
            s1_ ^= s1_ << 23;
            *s1_slot = s1_ ^ s0_ ^ (s1_ >> 18) ^ (s0_ >> 5);

            #[allow(clippy::cast_possible_truncation, reason = "intentional low 32 bits")]
            let lo = batch as u32;
            let hi = (batch >> 32) as u32;
            if let Some(first) = pair.first_mut() {
                *first = f32::from_bits((lo >> 9) | 0x3F80_0000);
            }
            if let Some(second) = pair.get_mut(1) {
                *second = f32::from_bits((hi >> 9) | 0x3F80_0000);
            }
        }
    }
}

/// Evaluates §K.5.2 `(s_r, s_g)` LUT strengths from `(X, Y)` samples.
#[must_use]
pub fn noise_strength(lut: &[f32; 8], x_sample: f32, y_sample: f32) -> (f32, f32) {
    let eval_one = |val: f32| -> f32 {
        let scaled = (val * 6.0).max(0.0);
        let (idx, frac) = if scaled >= 7.0 || !scaled.is_finite() {
            (6usize, 1.0f32)
        } else {
            let fl = scaled.floor();
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "scaled in [0.0, 7.0), floor in 0..=6"
            )]
            let idx = fl as usize;
            (idx.min(6), scaled - fl)
        };
        let lo = lut.get(idx).copied().unwrap_or(0.0);
        let hi = lut.get(idx + 1).copied().unwrap_or(0.0);
        (lo * (1.0 - frac) + hi * frac).clamp(0.0, 1.0)
    };
    let in_r = 0.5 * (y_sample + x_sample);
    let in_g = 0.5 * (y_sample - x_sample);
    (eval_one(in_r), eval_one(in_g))
}

fn convolve_laplacian_5x5(src: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; width.saturating_mul(height)];
    if width == 0 || height == 0 {
        return dst;
    }
    let mut my = [0usize; 5];
    let mut mx = [0usize; 5];
    for y in 0..height {
        #[allow(clippy::cast_possible_wrap, reason = "frame dimensions fit isize")]
        let yi = y as isize;
        for (slot, dy) in my.iter_mut().zip(-2isize..=2) {
            *slot = mirror_coord(yi + dy, height);
        }
        for x in 0..width {
            #[allow(clippy::cast_possible_wrap, reason = "frame dimensions fit isize")]
            let xi = x as isize;
            for (slot, dx) in mx.iter_mut().zip(-2isize..=2) {
                *slot = mirror_coord(xi + dx, width);
            }
            let mut sum_outer = 0.0f32;
            let mut center = 0.0f32;
            for (ky, &ry) in my.iter().enumerate() {
                let row_off = ry * width;
                for (kx, &rx) in mx.iter().enumerate() {
                    let s = src.get(row_off + rx).copied().unwrap_or(0.0);
                    if kx == 2 && ky == 2 {
                        center = s;
                    } else {
                        sum_outer += s;
                    }
                }
            }
            if let Some(out) = dst.get_mut(y * width + x) {
                *out = 0.16 * sum_outer - 3.84 * center;
            }
        }
    }
    dst
}

/// Synthesizes and adds §K.5.2 film-grain noise onto pre-CT `[X, Y, B]` planes.
///
/// For the first visible regular frame of a codestream, `seed0` is `1u64 << 32`.
///
/// # Errors
///
/// [`JpxlError::InvalidHeader`] if `group_dim == 0` or plane lengths mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "frame-level K.5.2 kernel takes planes, geometry, LUT, CfL, and seed"
)]
pub fn apply_noise_xyb(
    planes: &mut [Vec<f32>; 3],
    width: u32,
    height: u32,
    group_dim: u32,
    params: &NoiseParams,
    base_correlation_x: f32,
    base_correlation_b: f32,
    seed0: u64,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    if group_dim == 0 {
        return Err(JpxlError::InvalidHeader(
            "apply_noise_xyb requires non-zero group_dim".into(),
        ));
    }
    let w_usize = usize::try_from(width).unwrap_or(0);
    let h_usize = usize::try_from(height).unwrap_or(0);
    let len = w_usize.saturating_mul(h_usize);
    if planes.iter().any(|p| p.len() != len) {
        return Err(JpxlError::InvalidHeader(
            "apply_noise_xyb plane length mismatch".into(),
        ));
    }

    let q_params = params.quantized();
    let mut raw = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
    let groups_x = width.div_ceil(group_dim);
    let groups_y = height.div_ceil(group_dim);
    let mut batch = [0.0f32; 16];

    for gy in 0..groups_y {
        let y0 = gy * group_dim;
        let gh = (height - y0).min(group_dim) as usize;
        for gx in 0..groups_x {
            let x0 = gx * group_dim;
            let gw = (width - x0).min(group_dim) as usize;
            let seed1 = (u64::from(x0) << 32) | u64::from(y0);
            let mut rng = XorShift128Plus8::new(seed0, seed1);
            for raw_c in &mut raw {
                for ry in 0..gh {
                    let row_base = (y0 as usize + ry) * w_usize + x0 as usize;
                    let mut rx = 0usize;
                    while rx < gw {
                        rng.next_batch_f32(&mut batch);
                        let take = (gw - rx).min(16);
                        if let (Some(dst), Some(src)) = (
                            raw_c.get_mut(row_base + rx..row_base + rx + take),
                            batch.get(..take),
                        ) {
                            dst.copy_from_slice(src);
                        }
                        rx += 16;
                    }
                }
            }
        }
    }

    let r_ch = convolve_laplacian_5x5(&raw[0], w_usize, h_usize);
    let g_ch = convolve_laplacian_5x5(&raw[1], w_usize, h_usize);
    let b_ch = convolve_laplacian_5x5(&raw[2], w_usize, h_usize);

    let [px, py, pb] = planes;
    for idx in 0..len {
        let (Some(&xs), Some(&ys), Some(&bs)) = (px.get(idx), py.get(idx), pb.get(idx)) else {
            continue;
        };
        let a_r = r_ch.get(idx).copied().unwrap_or(0.0) * 0.22;
        let a_g = g_ch.get(idx).copied().unwrap_or(0.0) * 0.22;
        let a_b = b_ch.get(idx).copied().unwrap_or(0.0) * 0.22;
        let (s_r, s_g) = noise_strength(&q_params.lut, xs, ys);
        let n_r = (1.0 / 128.0) * a_r * s_r + (127.0 / 128.0) * a_b * s_r;
        let n_g = (1.0 / 128.0) * a_g * s_g + (127.0 / 128.0) * a_b * s_g;
        if let Some(slot) = px.get_mut(idx) {
            *slot = xs + base_correlation_x * (n_r + n_g) + n_r - n_g;
        }
        if let Some(slot) = py.get_mut(idx) {
            *slot = ys + n_r + n_g;
        }
        if let Some(slot) = pb.get_mut(idx) {
            *slot = bs + base_correlation_b * (n_r + n_g);
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn zero_lut_leaves_planes_exact() {
        let (w, h) = (32u32, 24u32);
        let n = (w * h) as usize;
        let orig = [vec![0.01f32; n], vec![0.42f32; n], vec![0.39f32; n]];
        let mut planes = orig.clone();
        apply_noise_xyb(
            &mut planes,
            w,
            h,
            256,
            &NoiseParams::default(),
            0.0,
            1.0,
            1u64 << 32,
        )
        .expect("zero noise");
        assert_eq!(planes, orig);
    }

    #[test]
    fn multigroup_noise_modulates_planes_deterministically() {
        let (w, h) = (272u32, 264u32);
        let n = (w * h) as usize;
        let base = [vec![0.0f32; n], vec![0.5f32; n], vec![0.5f32; n]];
        let params = NoiseParams::from_u10_lut([32, 48, 64, 64, 48, 32, 24, 16]);
        let mut a = base.clone();
        let mut b = base.clone();
        apply_noise_xyb(&mut a, w, h, 256, &params, 0.0, 1.0, 1u64 << 32).expect("run a");
        apply_noise_xyb(&mut b, w, h, 256, &params, 0.0, 1.0, 1u64 << 32).expect("run b");
        assert_eq!(a, b);
        assert_ne!(a[1], base[1]);
    }
}
