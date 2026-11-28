//! Non-separable 2x, 4x, and 8x upsampling kernels (ISO/IEC 18181-1 §K.2).
//!
//! Each input sample expands into a `k x k` block computed as a weighted sum
//! over the `5 x 5` half-sample-mirrored neighbourhood, clamped to the minimum
//! and maximum sample of that `5 x 5` window so high-contrast edges never ring.

use crate::error::{JpxlError, Result};

/// Default `metadata.up2_weight[15]` table (18181-1 §K.2).
#[allow(
    clippy::excessive_precision,
    reason = "verbatim 8-decimal constants from ISO/IEC 18181-1 §K.2"
)]
pub const DEFAULT_UP2: [f32; 15] = [
    -0.017_162_00,
    -0.034_523_03,
    -0.040_221_74,
    -0.029_210_14,
    -0.006_246_45,
    0.141_110_91,
    0.288_967_55,
    0.002_787_18,
    -0.016_102_67,
    0.566_615_50,
    0.037_776_07,
    -0.019_866_94,
    -0.031_447_31,
    -0.011_850_68,
    -0.002_135_39,
];

/// Default `metadata.up4_weight[55]` table (18181-1 §K.2).
#[allow(
    clippy::excessive_precision,
    reason = "verbatim 8-decimal constants from ISO/IEC 18181-1 §K.2"
)]
pub const DEFAULT_UP4: [f32; 55] = [
    -0.024_190_67,
    -0.034_919_87,
    -0.036_933_51,
    -0.030_942_85,
    -0.005_297_85,
    -0.016_634_32,
    -0.035_568_63,
    -0.038_889_05,
    -0.035_168_50,
    -0.009_894_69,
    0.236_519_58,
    0.333_929_45,
    -0.010_735_43,
    -0.013_131_81,
    -0.035_566_94,
    0.130_481_75,
    0.401_030_25,
    0.039_511_50,
    -0.020_775_84,
    0.469_141_98,
    -0.002_092_70,
    -0.014_845_89,
    -0.040_648_06,
    0.189_425_30,
    0.562_798_92,
    0.066_744_00,
    -0.023_354_94,
    -0.035_516_82,
    -0.007_548_30,
    -0.022_679_19,
    -0.023_635_78,
    0.003_158_04,
    -0.033_990_98,
    -0.013_595_19,
    -0.000_916_53,
    -0.003_354_67,
    -0.011_632_94,
    -0.016_102_94,
    -0.009_740_88,
    -0.001_916_22,
    -0.010_954_46,
    -0.031_984_64,
    -0.044_551_21,
    -0.027_997_90,
    -0.006_459_12,
    0.063_905_99,
    0.229_638_88,
    0.006_309_81,
    -0.018_973_49,
    0.675_372_68,
    0.084_833_69,
    -0.025_349_94,
    -0.022_051_97,
    -0.016_679_99,
    -0.003_844_43,
];

/// Default `metadata.up8_weight[210]` table (18181-1 §K.2).
#[allow(
    clippy::excessive_precision,
    reason = "verbatim 8-decimal constants from ISO/IEC 18181-1 §K.2"
)]
pub const DEFAULT_UP8: [f32; 210] = [
    -0.029_286_13,
    -0.037_063_53,
    -0.037_838_12,
    -0.033_245_58,
    -0.004_476_32,
    -0.025_194_06,
    -0.037_526_01,
    -0.039_015_08,
    -0.036_632_85,
    -0.006_466_49,
    -0.020_664_07,
    -0.038_386_33,
    -0.040_021_01,
    -0.039_000_35,
    -0.009_019_73,
    -0.016_263_93,
    -0.039_541_48,
    -0.040_466_20,
    -0.039_796_21,
    -0.012_244_85,
    0.298_953_28,
    0.357_577_08,
    -0.024_475_52,
    -0.010_817_48,
    -0.043_145_94,
    0.239_032_19,
    0.411_193_01,
    -0.005_730_46,
    -0.014_502_39,
    -0.042_468_45,
    0.175_676_18,
    0.452_206_43,
    0.022_877_57,
    -0.019_367_83,
    -0.035_832_55,
    0.115_724_72,
    0.474_167_33,
    0.062_844_40,
    -0.026_850_66,
    0.427_200_50,
    -0.022_489_39,
    -0.011_552_73,
    -0.045_627_55,
    0.286_894_96,
    0.490_938_69,
    -0.000_078_91,
    -0.015_459_26,
    -0.045_626_59,
    0.212_389_20,
    0.539_809_34,
    0.033_694_74,
    -0.020_702_11,
    -0.038_669_88,
    0.142_295_50,
    0.565_933_98,
    0.080_451_81,
    -0.028_882_98,
    -0.036_809_18,
    -0.005_422_29,
    -0.029_204_77,
    -0.027_885_74,
    -0.021_181_80,
    -0.039_424_02,
    -0.007_755_47,
    -0.024_336_14,
    -0.031_939_43,
    -0.020_308_28,
    -0.040_440_14,
    -0.010_740_16,
    -0.019_308_22,
    -0.036_203_99,
    -0.019_741_25,
    -0.039_195_45,
    -0.014_560_93,
    -0.000_450_72,
    -0.003_601_10,
    -0.010_202_07,
    -0.012_319_07,
    -0.006_389_88,
    -0.000_715_92,
    -0.002_791_22,
    -0.009_571_15,
    -0.012_883_27,
    -0.007_309_37,
    -0.001_077_83,
    -0.002_101_56,
    -0.008_907_05,
    -0.013_176_68,
    -0.008_138_95,
    -0.001_534_91,
    -0.021_284_81,
    -0.041_730_44,
    -0.048_314_87,
    -0.032_931_90,
    -0.005_252_60,
    -0.017_203_22,
    -0.040_527_36,
    -0.050_457_06,
    -0.036_073_17,
    -0.007_380_30,
    -0.013_417_64,
    -0.039_656_29,
    -0.051_516_16,
    -0.038_148_86,
    -0.010_058_19,
    0.189_682_73,
    0.330_636_84,
    -0.013_001_05,
    -0.013_729_50,
    -0.040_174_65,
    0.137_278_32,
    0.364_022_34,
    0.010_278_90,
    -0.018_321_07,
    -0.033_650_72,
    0.087_345_06,
    0.381_942_95,
    0.043_382_28,
    -0.025_259_93,
    0.564_081_26,
    0.004_583_52,
    -0.016_482_27,
    -0.048_878_68,
    0.245_855_19,
    0.620_261_35,
    0.043_148_07,
    -0.022_137_37,
    -0.041_580_14,
    0.166_372_89,
    0.650_270_23,
    0.096_216_36,
    -0.031_013_88,
    -0.040_827_42,
    -0.009_045_19,
    -0.027_909_22,
    -0.021_178_18,
    0.007_986_62,
    -0.039_957_11,
    -0.012_434_27,
    -0.022_317_05,
    -0.029_462_66,
    0.009_920_55,
    -0.036_002_83,
    -0.016_849_20,
    -0.001_116_84,
    -0.004_112_04,
    -0.012_971_30,
    -0.017_237_25,
    -0.010_225_45,
    -0.001_653_06,
    -0.003_131_10,
    -0.012_180_16,
    -0.017_632_66,
    -0.011_256_20,
    -0.002_316_63,
    -0.013_741_49,
    -0.037_976_20,
    -0.051_429_37,
    -0.031_173_07,
    -0.005_819_14,
    -0.010_640_03,
    -0.036_080_89,
    -0.052_721_68,
    -0.033_756_70,
    -0.007_955_86,
    0.096_281_04,
    0.271_299_91,
    -0.003_537_79,
    -0.017_341_51,
    -0.031_539_81,
    0.056_862_30,
    0.285_009_98,
    0.022_305_94,
    -0.023_749_55,
    0.682_143_26,
    0.050_180_48,
    -0.023_208_52,
    -0.043_836_16,
    0.184_594_74,
    0.715_179_75,
    0.108_056_13,
    -0.032_636_77,
    -0.036_376_39,
    -0.013_943_73,
    -0.025_112_03,
    -0.017_286_36,
    0.054_073_31,
    -0.028_675_68,
    -0.018_931_31,
    -0.002_408_54,
    -0.004_465_11,
    -0.016_361_87,
    -0.023_770_53,
    -0.015_228_48,
    -0.003_333_34,
    -0.008_199_75,
    -0.029_641_69,
    -0.044_992_87,
    -0.027_453_50,
    -0.006_124_08,
    0.027_274_16,
    0.194_466_00,
    0.001_598_32,
    -0.022_324_73,
    0.749_825_06,
    0.114_526_20,
    -0.033_480_48,
    -0.016_056_81,
    -0.020_703_39,
    -0.004_582_23,
];

/// Clause 5.2 half-sample mirror boundary mapping of `coord` into `0..extent`.
#[must_use]
pub fn mirror_coord(mut coord: isize, extent: usize) -> usize {
    if extent <= 1 {
        return 0;
    }
    #[allow(
        clippy::cast_possible_wrap,
        reason = "image dimensions fit inside isize"
    )]
    let n = extent as isize;
    while coord < 0 || coord >= n {
        if coord < 0 {
            coord = -coord - 1;
        } else {
            coord = 2 * n - 1 - coord;
        }
    }
    #[allow(clippy::cast_sign_loss, reason = "proved in 0..extent above")]
    let out = coord as usize;
    out
}

/// Evaluates §K.2's symmetric upper-triangular weight index for `(kx, ky)`
/// inside a `k x k` sub-pixel block and `(ix, iy)` inside the `5 x 5` window.
#[must_use]
pub fn weight_index(k: usize, kx: usize, ky: usize, ix: usize, iy: usize) -> usize {
    let half = k / 2;
    let j = if ky < half {
        iy + 5 * ky
    } else {
        (4 - iy) + 5 * (k - 1 - ky)
    };
    let i = if kx < half {
        ix + 5 * kx
    } else {
        (4 - ix) + 5 * (k - 1 - kx)
    };
    let y = i.min(j);
    let x = i.max(j);
    (5 * k * y) / 2 - (y * y.saturating_sub(1)) / 2 + x - y
}

/// Upsamples a single plane `input` (`src_w x src_h`) by `factor` (`1, 2, 4, 8`)
/// using §K.2's default weights and crops the result to `out_w x out_h`.
///
/// # Errors
///
/// [`JpxlError::InvalidHeader`] if `factor` is not `1, 2, 4, 8` or `input`
/// does not hold `src_w * src_h` samples.
pub fn upsample_plane_default(
    input: &[f32],
    src_w: u32,
    src_h: u32,
    factor: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<f32>> {
    let sw = usize::try_from(src_w).unwrap_or(0);
    let sh = usize::try_from(src_h).unwrap_or(0);
    if input.len() != sw.saturating_mul(sh) {
        return Err(JpxlError::InvalidHeader(
            "upsample_plane_default input length mismatch".into(),
        ));
    }
    let ow = usize::try_from(out_w).unwrap_or(0);
    let oh = usize::try_from(out_h).unwrap_or(0);
    if factor == 1 {
        if sw == ow && sh == oh {
            return Ok(input.to_vec());
        }
        let mut out = vec![0.0f32; ow.saturating_mul(oh)];
        for y in 0..oh.min(sh) {
            for x in 0..ow.min(sw) {
                if let (Some(dst), Some(&val)) = (out.get_mut(y * ow + x), input.get(y * sw + x)) {
                    *dst = val;
                }
            }
        }
        return Ok(out);
    }
    let (k, weights): (usize, &[f32]) = match factor {
        2 => (2, &DEFAULT_UP2),
        4 => (4, &DEFAULT_UP4),
        8 => (8, &DEFAULT_UP8),
        _ => {
            return Err(JpxlError::InvalidHeader(format!(
                "unsupported K.2 upsampling factor {factor}"
            )));
        }
    };
    if sw.saturating_mul(k) < ow || sh.saturating_mul(k) < oh {
        return Err(JpxlError::InvalidHeader(
            "upsampled plane smaller than target crop".into(),
        ));
    }
    // Pre-expand the `k x k` 5x5 kernels once.
    let mut kernels = vec![[0.0f32; 25]; k * k];
    for ky in 0..k {
        for kx in 0..k {
            if let Some(cell) = kernels.get_mut(ky * k + kx) {
                for iy in 0..5 {
                    for ix in 0..5 {
                        let idx = weight_index(k, kx, ky, ix, iy);
                        if let (Some(dst), Some(&w)) = (cell.get_mut(iy * 5 + ix), weights.get(idx))
                        {
                            *dst = w;
                        }
                    }
                }
            }
        }
    }

    let mut out = vec![0.0f32; ow.saturating_mul(oh)];
    let blocks_y = oh.div_ceil(k);
    let blocks_x = ow.div_ceil(k);
    for py in 0..blocks_y {
        for px in 0..blocks_x {
            let mut win = [0.0f32; 25];
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for iy in 0..5usize {
                #[allow(clippy::cast_possible_wrap, reason = "bounded coordinates")]
                let sy = mirror_coord(py as isize + iy as isize - 2, sh);
                for ix in 0..5usize {
                    #[allow(clippy::cast_possible_wrap, reason = "bounded coordinates")]
                    let sx = mirror_coord(px as isize + ix as isize - 2, sw);
                    let v = input.get(sy * sw + sx).copied().unwrap_or(0.0);
                    if let Some(slot) = win.get_mut(iy * 5 + ix) {
                        *slot = v;
                    }
                    w_min = w_min.min(v);
                    w_max = w_max.max(v);
                }
            }
            for ky in 0..k {
                let dy = py * k + ky;
                if dy >= oh {
                    continue;
                }
                for kx in 0..k {
                    let dx = px * k + kx;
                    if dx >= ow {
                        continue;
                    }
                    let Some(kern) = kernels.get(ky * k + kx) else {
                        continue;
                    };
                    let mut sum = 0.0f32;
                    for (&s, &wt) in win.iter().zip(kern.iter()) {
                        sum += s * wt;
                    }
                    if let Some(dst) = out.get_mut(dy * ow + dx) {
                        *dst = sum.clamp(w_min, w_max);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Box-downsamples a full-resolution plane (`width x height`) by `factor` (`2, 4, 8`)
/// into `ceil(width / factor) x ceil(height / factor)` with edge replication.
#[must_use]
pub fn downsample_plane_box(
    input: &[f32],
    width: u32,
    height: u32,
    factor: u32,
) -> (u32, u32, Vec<f32>) {
    let f = factor.max(1);
    if f == 1 {
        return (width, height, input.to_vec());
    }
    let out_w = width.div_ceil(f);
    let out_h = height.div_ceil(f);
    let w_usize = usize::try_from(width).unwrap_or(0);
    let h_usize = usize::try_from(height).unwrap_or(0);
    let f_usize = usize::try_from(f).unwrap_or(1);
    let norm = 1.0f32 / ((f * f) as f32);
    let mut out = Vec::with_capacity((out_w as usize).saturating_mul(out_h as usize));
    for by in 0..(out_h as usize) {
        for bx in 0..(out_w as usize) {
            let mut sum = 0.0f32;
            for dy in 0..f_usize {
                let sy = (by * f_usize + dy).min(h_usize.saturating_sub(1));
                for dx in 0..f_usize {
                    let sx = (bx * f_usize + dx).min(w_usize.saturating_sub(1));
                    sum += input.get(sy * w_usize + sx).copied().unwrap_or(0.0);
                }
            }
            out.push(sum * norm);
        }
    }
    (out_w, out_h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_plane_upsamples_identically_for_all_factors() {
        let src = vec![0.42f32; 7 * 5];
        for (factor, ow, oh) in [(1, 7, 5), (2, 13, 9), (4, 27, 19), (8, 53, 37)] {
            let up = upsample_plane_default(&src, 7, 5, factor, ow, oh).expect("upsample");
            assert_eq!(up.len(), (ow * oh) as usize);
            for v in up {
                assert!((v - 0.42).abs() < 1e-5, "factor {factor}: {v}");
            }
        }
    }
}
