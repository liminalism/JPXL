//! Deterministic colour reduction for the text/UI candidate ladder.
//!
//! The routed competition ([`crate::content_class`]) encodes colour-reduced
//! copies of a census-sparse frame with the lossless Modular path and lets
//! the canonical metric arbitrate. This module produces those copies: a
//! weighted median-cut palette over the frame's exact colour histogram,
//! nearest-palette remapping, and no dithering (dither entropy is exactly
//! what the ladder exists to avoid). Everything is integer arithmetic with
//! total orderings, so the same frame reduces identically on every host,
//! worker count, and allocator.
//!
//! The input contract matches the classifier's routing rule: the frame has
//! at most [`crate::content_class::ROUTE_MAX_COLOURS`] unique colours, so
//! the histogram, the cut, and the remap all run over the unique colours
//! (tens of thousands), not the pixels.

#![allow(
    clippy::indexing_slicing,
    reason = "the median cut walks box ranges it constructed inside the colour array"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "colour components are u8 by construction and counts fit their targets"
)]

use std::collections::HashMap;

/// A frame reduced to at most `k` colours, in interleaved 8-bit sRGB.
#[derive(Debug, Clone)]
pub struct ReducedFrame {
    /// Interleaved RGB, same dimensions as the input.
    pub rgb: Vec<u8>,
    /// Palette size actually used (min of `k` and the unique-colour count).
    pub palette_len: u32,
    /// The reduction changed no pixel: the source already fit `k` colours.
    pub exact: bool,
}

/// The frame's exact colour histogram, built once and shared by every rung
/// of the candidate ladder (the pixel pass is the only part of a reduction
/// that scales with the frame, so paying it per rung doubles the ladder's
/// fixed cost for nothing).
pub struct ColourHistogram {
    /// Unique colours with their pixel counts, sorted by packed RGB key.
    colours: Vec<([u8; 3], u64)>,
}

impl ColourHistogram {
    /// Builds the exact histogram, or `None` when the frame has more than
    /// `colour_cap` unique colours — the caller routed something the
    /// classifier should not have passed, so a misrouted dense frame
    /// degrades to "no candidate", never to a slow one.
    #[must_use]
    pub fn build(rgb: &[u8], colour_cap: u32) -> Option<Self> {
        let mut histogram: HashMap<u32, u64> = HashMap::new();
        for px in rgb.chunks_exact(3) {
            let key = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
            *histogram.entry(key).or_insert(0) += 1;
            if histogram.len() > colour_cap as usize {
                return None;
            }
        }
        let mut colours: Vec<([u8; 3], u64)> = histogram
            .iter()
            .map(|(&key, &w)| ([(key >> 16) as u8, (key >> 8) as u8, key as u8], w))
            .collect();
        colours.sort_unstable_by_key(|(c, _)| (c[0], c[1], c[2]));
        Some(Self { colours })
    }

    /// The number of unique colours in the frame.
    #[must_use]
    pub fn unique_colours(&self) -> usize {
        self.colours.len()
    }
}

/// Converts an 8-bit sRGB colour into deterministic perceptual fixed-point XYB
/// `(X_scaled, Y_scaled, B_minus_Y_scaled)` so median-cut box splits and
/// nearest-colour matching weight opponent red-green (`8 * X`), luma (`Y`), and
/// blue-yellow (`0.5 * (B - Y)`) perceptually rather than Euclidean sRGB.
#[inline]
fn srgb8_to_perceptual_xyb_fp(c: [u8; 3]) -> [i32; 3] {
    use jpxl_core::color::{linear_srgb_to_xyb, srgb_to_linear};
    let r = srgb_to_linear(f32::from(c[0]) * (1.0 / 255.0));
    let g = srgb_to_linear(f32::from(c[1]) * (1.0 / 255.0));
    let b = srgb_to_linear(f32::from(c[2]) * (1.0 / 255.0));
    let [x, y, zb] = linear_srgb_to_xyb([r, g, b]);
    let scale = 65_536.0f32;
    [
        (x * 8.0 * scale).round() as i32,
        (y * scale).round() as i32,
        ((zb - y) * 0.5 * scale).round() as i32,
    ]
}

/// One box of the median cut: a range of the colour array plus its perceptual
/// XYB bounds.
struct CutBox {
    start: usize,
    end: usize,
    weight: u64,
    min: [i32; 3],
    max: [i32; 3],
}

impl CutBox {
    fn of(colours: &[([u8; 3], [i32; 3], u64)]) -> (u64, [i32; 3], [i32; 3]) {
        let mut weight = 0u64;
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        for (_, p, w) in colours {
            weight += w;
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }
        (weight, min, max)
    }

    fn longest_axis(&self) -> usize {
        let spans = [
            i64::from(self.max[0]) - i64::from(self.min[0]),
            i64::from(self.max[1]) - i64::from(self.min[1]),
            i64::from(self.max[2]) - i64::from(self.min[2]),
        ];
        // Ties break toward the lowest axis index: deterministic.
        let mut best = 0;
        for axis in 1..3 {
            if spans[axis] > spans[best] {
                best = axis;
            }
        }
        best
    }

    fn span(&self) -> i64 {
        (i64::from(self.max[0]) - i64::from(self.min[0]))
            + (i64::from(self.max[1]) - i64::from(self.min[1]))
            + (i64::from(self.max[2]) - i64::from(self.min[2]))
    }
}

/// Reduces an interleaved 8-bit sRGB frame to at most `k` colours.
///
/// Returns `None` when the frame has more than `colour_cap` unique colours —
/// the caller routed something the classifier should not have passed — so a
/// misrouted dense frame degrades to "no candidate", never to a slow one.
#[must_use]
pub fn reduce_to_k_colours(rgb: &[u8], k: u32, colour_cap: u32) -> Option<ReducedFrame> {
    let histogram = ColourHistogram::build(rgb, colour_cap)?;
    Some(reduce_with_histogram(rgb, &histogram, k))
}

/// Reduces a frame to at most `k` colours over a prebuilt histogram.
///
/// The ladder builds one [`ColourHistogram`] and calls this per rung, so
/// only the remap pass (and the cut, which runs over unique colours, not
/// pixels) is paid again.
#[must_use]
pub fn reduce_with_histogram(rgb: &[u8], histogram: &ColourHistogram, k: u32) -> ReducedFrame {
    let k = k.max(2);
    if histogram.colours.len() <= k as usize {
        return ReducedFrame {
            rgb: rgb.to_vec(),
            palette_len: histogram.colours.len() as u32,
            exact: true,
        };
    }

    // Attach perceptual fixed-point XYB coordinates once per unique colour.
    let mut colours: Vec<([u8; 3], [i32; 3], u64)> = histogram
        .colours
        .iter()
        .map(|&(c, w)| (c, srgb8_to_perceptual_xyb_fp(c), w))
        .collect();

    // Perceptual XYB weighted median cut: repeatedly split the box with the
    // widest perceptual span at the weighted median of its longest XYB axis.
    let (weight, min, max) = CutBox::of(&colours);
    let mut boxes = vec![CutBox {
        start: 0,
        end: colours.len(),
        weight,
        min,
        max,
    }];
    while boxes.len() < k as usize {
        let Some(pick) = (0..boxes.len())
            .filter(|&i| boxes[i].end - boxes[i].start > 1)
            .max_by_key(|&i| (boxes[i].span(), usize::MAX - i))
        else {
            break;
        };
        let cut = &boxes[pick];
        let axis = cut.longest_axis();
        let slice = &mut colours[cut.start..cut.end];
        slice.sort_unstable_by_key(|(c, p, _)| (p[axis], c[0], c[1], c[2]));
        let half = cut.weight / 2;
        let mut acc = 0u64;
        let mut split = 1usize;
        for (i, (_, _, w)) in slice.iter().enumerate() {
            acc += w;
            if acc >= half {
                split = i + 1;
                break;
            }
        }
        let split = split.clamp(1, slice.len() - 1);
        let (start, end) = (cut.start, cut.end);
        let mid = start + split;
        let (w_lo, min_lo, max_lo) = CutBox::of(&colours[start..mid]);
        let (w_hi, min_hi, max_hi) = CutBox::of(&colours[mid..end]);
        boxes[pick] = CutBox {
            start,
            end: mid,
            weight: w_lo,
            min: min_lo,
            max: max_lo,
        };
        boxes.push(CutBox {
            start: mid,
            end,
            weight: w_hi,
            min: min_hi,
            max: max_hi,
        });
    }

    // Each box becomes its weighted mean sRGB colour (preserving neutral greys
    // identically) paired with its perceptual XYB coordinate for nearest remap.
    let palette: Vec<([u8; 3], [i32; 3])> = boxes
        .iter()
        .map(|b| {
            let mut sums = [0u64; 3];
            let mut weight = 0u64;
            for (c, _, w) in &colours[b.start..b.end] {
                for axis in 0..3 {
                    sums[axis] += u64::from(c[axis]) * w;
                }
                weight += w;
            }
            let weight = weight.max(1);
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a weighted mean of u8 samples is a u8"
            )]
            let mean_rgb = [
                ((sums[0] + weight / 2) / weight) as u8,
                ((sums[1] + weight / 2) / weight) as u8,
                ((sums[2] + weight / 2) / weight) as u8,
            ];
            (mean_rgb, srgb8_to_perceptual_xyb_fp(mean_rgb))
        })
        .collect();

    // Nearest palette entry per unique colour in perceptual XYB space.
    let mut mapping: HashMap<u32, [u8; 3]> = HashMap::with_capacity(colours.len());
    for (c, cp, _) in &colours {
        let mut best = 0usize;
        let mut best_d = u64::MAX;
        for (i, (_, pp)) in palette.iter().enumerate() {
            let d: u64 = (0..3)
                .map(|axis| {
                    let delta = i64::from(cp[axis]) - i64::from(pp[axis]);
                    (delta * delta) as u64
                })
                .sum();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        let key = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        mapping.insert(key, palette.get(best).map_or([0; 3], |(rgb_p, _)| *rgb_p));
    }

    let mut out = Vec::with_capacity(rgb.len());
    for px in rgb.chunks_exact(3) {
        let key = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
        let mapped = mapping.get(&key).copied().unwrap_or([px[0], px[1], px[2]]);
        out.extend_from_slice(&mapped);
    }
    ReducedFrame {
        rgb: out,
        palette_len: palette.len() as u32,
        exact: false,
    }
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "test fixtures index buffers they sized"
)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_within_the_budget_passes_through_exactly() {
        let rgb: Vec<u8> = (0..64u8).flat_map(|i| [i % 4 * 60, 10, 200]).collect();
        let reduced = reduce_to_k_colours(&rgb, 8, 1 << 16).expect("sparse");
        assert!(reduced.exact);
        assert_eq!(reduced.rgb, rgb);
        assert_eq!(reduced.palette_len, 4);
    }

    #[test]
    fn reduction_is_deterministic_and_respects_k() {
        // 256 distinct greys -> 16 palette entries, same result twice.
        let rgb: Vec<u8> = (0..=255u8).flat_map(|v| [v, v, v]).collect();
        let a = reduce_to_k_colours(&rgb, 16, 1 << 16).expect("sparse");
        let b = reduce_to_k_colours(&rgb, 16, 1 << 16).expect("sparse");
        assert_eq!(a.rgb, b.rgb);
        assert!(!a.exact);
        assert!(a.palette_len <= 16);
        let unique: std::collections::HashSet<[u8; 3]> =
            a.rgb.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        assert!(unique.len() <= 16, "{} colours", unique.len());
        // Weighted means of grey inputs stay grey and close to their box.
        for (src, out) in rgb.chunks_exact(3).zip(a.rgb.chunks_exact(3)) {
            assert_eq!(out[0], out[1]);
            assert_eq!(out[1], out[2]);
            assert!((i32::from(src[0]) - i32::from(out[0])).abs() <= 16);
        }
    }

    #[test]
    fn a_dense_frame_is_refused() {
        let rgb: Vec<u8> = (0..3000u32)
            .flat_map(|i| (i * 3..i * 3 + 3).map(|v| (v % 251) as u8))
            .collect();
        assert!(reduce_to_k_colours(&rgb, 64, 16).is_none());
    }
}
