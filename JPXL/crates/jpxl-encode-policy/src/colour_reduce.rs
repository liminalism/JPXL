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

/// Tiny deterministic open-addressed `u32 -> V` table using multiplicative
/// mixing (no SipHash overhead on multi-million-pixel UI frames).
struct FastU32Map<V: Copy + Default> {
    keys: Vec<u32>,
    vals: Vec<V>,
    len: usize,
    mask: usize,
}

const EMPTY_KEY: u32 = u32::MAX;

impl<V: Copy + Default> FastU32Map<V> {
    fn with_capacity(cap: usize) -> Self {
        let slots = cap.saturating_mul(2).max(64).next_power_of_two();
        Self {
            keys: vec![EMPTY_KEY; slots],
            vals: vec![V::default(); slots],
            len: 0,
            mask: slots - 1,
        }
    }

    #[inline]
    fn hash(key: u32) -> usize {
        key.wrapping_mul(0x9E37_79B9) as usize
    }

    fn grow(&mut self) {
        let new_slots = self.keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.keys, vec![EMPTY_KEY; new_slots]);
        let old_vals = std::mem::replace(&mut self.vals, vec![V::default(); new_slots]);
        self.mask = new_slots - 1;
        for (k, v) in old_keys.into_iter().zip(old_vals) {
            if k != EMPTY_KEY {
                let mut i = Self::hash(k) & self.mask;
                while self.keys[i] != EMPTY_KEY {
                    i = (i + 1) & self.mask;
                }
                self.keys[i] = k;
                self.vals[i] = v;
            }
        }
    }

    #[inline]
    fn entry_mut(&mut self, key: u32) -> &mut V {
        debug_assert!(key <= 0x00FF_FFFF);
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut i = Self::hash(key) & self.mask;
        loop {
            let k = self.keys[i];
            if k == key {
                return &mut self.vals[i];
            }
            if k == EMPTY_KEY {
                self.keys[i] = key;
                self.len += 1;
                return &mut self.vals[i];
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u32, val: V) {
        *self.entry_mut(key) = val;
    }

    #[inline]
    fn get(&self, key: u32) -> Option<V> {
        let mut i = Self::hash(key) & self.mask;
        loop {
            let k = self.keys[i];
            if k == key {
                return Some(self.vals[i]);
            }
            if k == EMPTY_KEY {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }

    fn iter(&self) -> impl Iterator<Item = (u32, V)> + '_ {
        self.keys
            .iter()
            .zip(self.vals.iter())
            .filter_map(|(&k, &v)| (k != EMPTY_KEY).then_some((k, v)))
    }
}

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
    /// Unique colours with their precomputed perceptual fixed-point XYB coords
    /// and pixel counts, sorted by packed RGB key.
    colours: Vec<([u8; 3], [i32; 3], u64)>,
}

impl ColourHistogram {
    /// Builds the exact histogram, or `None` when the frame has more than
    /// `colour_cap` unique colours — the caller routed something the
    /// classifier should not have passed, so a misrouted dense frame
    /// degrades to "no candidate", never to a slow one.
    #[must_use]
    pub fn build(rgb: &[u8], colour_cap: u32) -> Option<Self> {
        Self::build_with(rgb, colour_cap, None)
    }

    /// Parallel-capable variant of [`Self::build`]: partitions large frames
    /// across worker stripes with local [`FastU32Map`] tables and merges in
    /// stripe order. Bit-identical to [`Self::build`].
    #[must_use]
    pub fn build_with(
        rgb: &[u8],
        colour_cap: u32,
        executor: Option<&jpxl_encode::EncodeExecutor>,
    ) -> Option<Self> {
        let cap = colour_cap as usize;
        let pixels = rgb.len() / 3;
        let workers = executor
            .filter(|e| e.resources().parallel_groups())
            .map_or(1, |e| e.resources().threads.max(1));
        if workers <= 1 || pixels < 65_536 {
            let mut histogram: FastU32Map<u64> = FastU32Map::with_capacity(
                usize::try_from(colour_cap.min(65_536)).unwrap_or(65_536),
            );
            for px in rgb.chunks_exact(3) {
                let key = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
                *histogram.entry_mut(key) += 1;
                if histogram.len > cap {
                    return None;
                }
            }
            let mut colours: Vec<([u8; 3], [i32; 3], u64)> = histogram
                .iter()
                .map(|(key, w)| {
                    let c = [(key >> 16) as u8, (key >> 8) as u8, key as u8];
                    (c, srgb8_to_perceptual_xyb_fp(c), w)
                })
                .collect();
            colours.sort_unstable_by_key(|(c, _, _)| (c[0], c[1], c[2]));
            return Some(Self { colours });
        }

        let exec = executor?;
        let stripes = workers.min(8);
        let stripe_px = pixels.div_ceil(stripes);
        let parts: Vec<Option<FastU32Map<u64>>> = exec
            .map_ordered(stripes, |si| {
                let lo = si.saturating_mul(stripe_px).min(pixels).saturating_mul(3);
                let hi = (si + 1)
                    .saturating_mul(stripe_px)
                    .min(pixels)
                    .saturating_mul(3);
                let mut local: FastU32Map<u64> = FastU32Map::with_capacity(
                    usize::try_from(colour_cap.min(16_384)).unwrap_or(16_384),
                );
                for px in rgb[lo..hi].chunks_exact(3) {
                    let key = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
                    *local.entry_mut(key) += 1;
                    if local.len > cap {
                        return Ok::<_, ()>(None);
                    }
                }
                Ok(Some(local))
            })
            .ok()?;

        let mut merged: Option<FastU32Map<u64>> = None;
        for part in parts {
            let local = part?;
            if let Some(ref mut acc) = merged {
                for (k, w) in local.iter() {
                    *acc.entry_mut(k) += w;
                    if acc.len > cap {
                        return None;
                    }
                }
            } else {
                merged = Some(local);
            }
        }
        let histogram = merged.unwrap_or_else(|| FastU32Map::with_capacity(64));
        let mut colours: Vec<([u8; 3], [i32; 3], u64)> = histogram
            .iter()
            .map(|(key, w)| {
                let c = [(key >> 16) as u8, (key >> 8) as u8, key as u8];
                (c, srgb8_to_perceptual_xyb_fp(c), w)
            })
            .collect();
        colours.sort_unstable_by_key(|(c, _, _)| (c[0], c[1], c[2]));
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

/// One box of the 3D Ward/Wu variance-minimizing cut: a slice of the colour
/// array plus its precomputed optimal single-axis split.
struct CutBox {
    start: usize,
    end: usize,
    best_gain: i128,
    best_axis: usize,
    best_split: usize,
}

#[inline]
fn norm2_i128(s: [i128; 3]) -> i128 {
    s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
}

#[inline]
fn round_div_i128(num: i128, den: i128) -> i32 {
    if den <= 0 {
        return 0;
    }
    let q = if num >= 0 {
        (num + den / 2) / den
    } else {
        (num - den / 2) / den
    };
    q.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
}

impl CutBox {
    /// Builds a box over `colours[start..end]` and scans all 3 perceptual XYB
    /// axes in `O(m log m)` to find the exact split point maximizing weighted
    /// SSE reduction `||S_L||^2 / W_L + ||S_R||^2 / W_R - ||S||^2 / W`.
    fn build(colours: &mut [([u8; 3], [i32; 3], u64)], start: usize, end: usize) -> Self {
        let slice = &mut colours[start..end];
        let m = slice.len();
        if m <= 1 {
            return Self {
                start,
                end,
                best_gain: 0,
                best_axis: 0,
                best_split: 0,
            };
        }

        let mut total_w = 0i128;
        let mut total_s = [0i128; 3];
        for &(_, p, w) in slice.iter() {
            let wi = i128::from(w);
            total_w += wi;
            total_s[0] += wi * i128::from(p[0]);
            total_s[1] += wi * i128::from(p[1]);
            total_s[2] += wi * i128::from(p[2]);
        }
        let base = if total_w > 0 {
            norm2_i128(total_s) / total_w
        } else {
            0
        };

        let mut best_gain = -1i128;
        let mut best_axis = 0usize;
        let mut best_split = 1usize;

        for axis in 0..3 {
            slice.sort_unstable_by_key(|(c, p, _)| (p[axis], c[0], c[1], c[2]));
            let mut w_l = 0i128;
            let mut s_l = [0i128; 3];
            for i in 0..m - 1 {
                let wi = i128::from(slice[i].2);
                let p = slice[i].1;
                w_l += wi;
                s_l[0] += wi * i128::from(p[0]);
                s_l[1] += wi * i128::from(p[1]);
                s_l[2] += wi * i128::from(p[2]);
                if slice[i].1[axis] == slice[i + 1].1[axis] {
                    continue;
                }
                let w_r = total_w - w_l;
                if w_l <= 0 || w_r <= 0 {
                    continue;
                }
                let s_r = [
                    total_s[0] - s_l[0],
                    total_s[1] - s_l[1],
                    total_s[2] - s_l[2],
                ];
                let gain = (norm2_i128(s_l) / w_l + norm2_i128(s_r) / w_r - base).max(0);
                if gain > best_gain {
                    best_gain = gain;
                    best_axis = axis;
                    best_split = i + 1;
                }
            }
        }

        if best_gain < 0 {
            // Degenerate box where all entries share identical XYB coordinates:
            // split cleanly at the midpoint with zero gain.
            best_gain = 0;
            best_axis = 0;
            best_split = m / 2;
        }

        Self {
            start,
            end,
            best_gain,
            best_axis,
            best_split: best_split.clamp(1, m - 1),
        }
    }
}

/// Number of deterministic weighted Lloyd (k-means) refinement iterations in
/// perceptual XYB space after the initial 3D Ward/Wu cut.
const LLOYD_ITERS: usize = 4;

/// Exact nearest centroid index in perceptual XYB space using 1D Y-sorted
/// outward pruning. Bit-identical to a full linear scan (breaking ties to the
/// smaller original index), while visiting a small local Y neighbourhood.
#[inline]
fn nearest_xyb_y_sorted(cp: [i32; 3], sorted: &[([i32; 3], usize)]) -> usize {
    #[inline]
    fn update_best(
        cp: [i32; 3],
        pp: [i32; 3],
        orig_idx: usize,
        best_d: &mut u64,
        best_idx: &mut usize,
    ) {
        let d0 = i64::from(cp[0]) - i64::from(pp[0]);
        let d1 = i64::from(cp[1]) - i64::from(pp[1]);
        let d2 = i64::from(cp[2]) - i64::from(pp[2]);
        let d = (d0 * d0) as u64 + (d1 * d1) as u64 + (d2 * d2) as u64;
        if d < *best_d || (d == *best_d && orig_idx < *best_idx) {
            *best_d = d;
            *best_idx = orig_idx;
        }
    }

    if sorted.is_empty() {
        return 0;
    }
    let pos = sorted.partition_point(|&(pp, _)| pp[1] < cp[1]);
    let mut best_idx = usize::MAX;
    let mut best_d = u64::MAX;

    let mut right = pos;
    let mut left = pos;
    if let Some(&(pp, orig_idx)) = sorted.get(right) {
        update_best(cp, pp, orig_idx, &mut best_d, &mut best_idx);
        right += 1;
    }
    if left > 0 {
        left -= 1;
        if let Some(&(pp, orig_idx)) = sorted.get(left) {
            update_best(cp, pp, orig_idx, &mut best_d, &mut best_idx);
        }
    }

    while let Some(&(pp, orig_idx)) = sorted.get(right) {
        let dy = i64::from(pp[1]) - i64::from(cp[1]);
        if (dy * dy) as u64 > best_d {
            break;
        }
        update_best(cp, pp, orig_idx, &mut best_d, &mut best_idx);
        right += 1;
    }
    while left > 0 {
        left -= 1;
        if let Some(&(pp, orig_idx)) = sorted.get(left) {
            let dy = i64::from(cp[1]) - i64::from(pp[1]);
            if (dy * dy) as u64 > best_d {
                break;
            }
            update_best(cp, pp, orig_idx, &mut best_d, &mut best_idx);
        }
    }
    best_idx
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

/// Precomputed deterministic colour-to-palette lookup table built from a
/// [`ColourHistogram`] without allocating or writing a full-resolution frame.
///
/// Surrogate probes can map and box-downscale directly through
/// [`Self::map_pixel`] with zero full-frame allocation; only the winning rung
/// calls [`materialize_reduced_rgb_with`] to build [`ReducedFrame::rgb`].
pub struct PaletteMapping {
    mapping: FastU32Map<[u8; 3]>,
    palette_len: u32,
    exact: bool,
}

impl PaletteMapping {
    /// Palette size actually used (min of `k` and the unique-colour count).
    #[must_use]
    pub const fn palette_len(&self) -> u32 {
        self.palette_len
    }

    /// True when the source already fit inside `k` colours unchanged.
    #[must_use]
    pub const fn exact(&self) -> bool {
        self.exact
    }

    /// Maps one 8-bit sRGB pixel to its deterministic nearest palette entry.
    #[inline]
    #[must_use]
    pub fn map_pixel(&self, px: [u8; 3]) -> [u8; 3] {
        if self.exact {
            return px;
        }
        let key = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
        self.mapping.get(key).unwrap_or(px)
    }
}

/// Builds the deterministic `k`-colour palette lookup table over `histogram`
/// without allocating or rewriting any pixel buffer.
#[must_use]
pub fn build_palette_mapping(histogram: &ColourHistogram, k: u32) -> PaletteMapping {
    let k = k.max(2);
    if histogram.colours.len() <= k as usize {
        return PaletteMapping {
            mapping: FastU32Map::with_capacity(0),
            palette_len: histogram.colours.len() as u32,
            exact: true,
        };
    }

    // Reuse precomputed perceptual fixed-point XYB coordinates from the histogram.
    let mut colours: Vec<([u8; 3], [i32; 3], u64)> = histogram.colours.clone();
    let frame_total_pixels: u64 = colours.iter().map(|&(_, _, w)| w).sum::<u64>().max(1);

    // 1. 3D Ward/Wu variance-minimizing splits: always split the box whose
    //    optimal axis cut yields the largest weighted perceptual SSE drop.
    let n_colours = colours.len();
    let mut boxes = vec![CutBox::build(&mut colours, 0, n_colours)];
    while boxes.len() < k as usize {
        let Some(pick) = (0..boxes.len())
            .filter(|&i| boxes[i].end - boxes[i].start > 1)
            .max_by_key(|&i| (boxes[i].best_gain, usize::MAX - i))
        else {
            break;
        };
        let start = boxes[pick].start;
        let end = boxes[pick].end;
        let axis = boxes[pick].best_axis;
        let split = boxes[pick].best_split;
        colours[start..end].sort_unstable_by_key(|(c, p, _)| (p[axis], c[0], c[1], c[2]));
        let mid = start + split;
        boxes[pick] = CutBox::build(&mut colours, start, mid);
        boxes.push(CutBox::build(&mut colours, mid, end));
    }

    // Seed perceptual XYB centroids from the Ward/Wu boxes' weighted means.
    let num_clusters = boxes.len();
    let mut centroids: Vec<[i32; 3]> = Vec::with_capacity(num_clusters);
    for b in &boxes {
        let mut s = [0i128; 3];
        let mut w_tot = 0i128;
        for &(_, p, w) in &colours[b.start..b.end] {
            let wi = i128::from(w);
            w_tot += wi;
            s[0] += wi * i128::from(p[0]);
            s[1] += wi * i128::from(p[1]);
            s[2] += wi * i128::from(p[2]);
        }
        let w_tot = w_tot.max(1);
        centroids.push([
            round_div_i128(s[0], w_tot),
            round_div_i128(s[1], w_tot),
            round_div_i128(s[2], w_tot),
        ]);
    }

    // Canonical order on unique colours makes Lloyd updates independent of box order.
    colours.sort_unstable_by_key(|(c, _, _)| (c[0], c[1], c[2]));

    // 2. Deterministic weighted Lloyd (k-means) refinement in perceptual XYB.
    let mut assign = vec![usize::MAX; colours.len()];
    let mut sums_p = vec![[0i128; 3]; num_clusters];
    let mut weights_p = vec![0i128; num_clusters];
    let mut sorted_centroids: Vec<([i32; 3], usize)> = Vec::with_capacity(num_clusters);
    for _ in 0..LLOYD_ITERS {
        sorted_centroids.clear();
        for (j, &pp) in centroids.iter().enumerate() {
            sorted_centroids.push((pp, j));
        }
        sorted_centroids.sort_unstable_by_key(|&(pp, j)| (pp[1], j));
        let mut changed = false;
        for (idx, &(_, cp, _)) in colours.iter().enumerate() {
            let best = nearest_xyb_y_sorted(cp, &sorted_centroids);
            if assign[idx] != best {
                assign[idx] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        sums_p.fill([0i128; 3]);
        weights_p.fill(0i128);
        for (&(_, cp, w), &cluster) in colours.iter().zip(assign.iter()) {
            let wi = i128::from(w);
            weights_p[cluster] += wi;
            sums_p[cluster][0] += wi * i128::from(cp[0]);
            sums_p[cluster][1] += wi * i128::from(cp[1]);
            sums_p[cluster][2] += wi * i128::from(cp[2]);
        }
        for j in 0..num_clusters {
            let wt = weights_p[j];
            if wt > 0 {
                centroids[j] = [
                    round_div_i128(sums_p[j][0], wt),
                    round_div_i128(sums_p[j][1], wt),
                    round_div_i128(sums_p[j][2], wt),
                ];
            }
        }
    }

    // 3. Final RGB extraction with dominant-mode snapping: if a cluster's modal
    //    source colour holds >= 65% of that cluster's weight (or >= 5% of total
    //    frame pixels), lock the palette entry to that exact RGB so flat UI
    //    backgrounds and solid glyph cores never drift.
    let mut rgb_sums = vec![[0u64; 3]; num_clusters];
    let mut rgb_weights = vec![0u64; num_clusters];
    let mut mode_rgb = vec![([0u8; 3], 0u64); num_clusters];
    for (&(c, _, w), &cluster) in colours.iter().zip(assign.iter()) {
        rgb_sums[cluster][0] += u64::from(c[0]) * w;
        rgb_sums[cluster][1] += u64::from(c[1]) * w;
        rgb_sums[cluster][2] += u64::from(c[2]) * w;
        rgb_weights[cluster] += w;
        if w > mode_rgb[cluster].1 {
            mode_rgb[cluster] = (c, w);
        }
    }

    let mut palette: Vec<([u8; 3], [i32; 3])> = Vec::with_capacity(num_clusters);
    for j in 0..num_clusters {
        let wt = rgb_weights[j];
        if wt == 0 {
            continue;
        }
        let (m_rgb, m_w) = mode_rgb[j];
        let snap_to_mode = u128::from(m_w) * 100 >= u128::from(wt) * 65
            || u128::from(m_w) * 20 >= u128::from(frame_total_pixels);
        let chosen_rgb = if snap_to_mode {
            m_rgb
        } else {
            [
                ((rgb_sums[j][0] + wt / 2) / wt) as u8,
                ((rgb_sums[j][1] + wt / 2) / wt) as u8,
                ((rgb_sums[j][2] + wt / 2) / wt) as u8,
            ]
        };
        palette.push((chosen_rgb, srgb8_to_perceptual_xyb_fp(chosen_rgb)));
    }
    palette.sort_unstable_by_key(|(c, _)| (c[0], c[1], c[2]));
    palette.dedup_by_key(|(c, _)| *c);

    // 4. Nearest final palette entry per unique colour in perceptual XYB space.
    let mut sorted_palette: Vec<([i32; 3], usize)> = palette
        .iter()
        .enumerate()
        .map(|(i, &(_, pp))| (pp, i))
        .collect();
    sorted_palette.sort_unstable_by_key(|&(pp, i)| (pp[1], i));
    let mut mapping: FastU32Map<[u8; 3]> = FastU32Map::with_capacity(colours.len());
    for &(c, cp, _) in &colours {
        let best = nearest_xyb_y_sorted(cp, &sorted_palette);
        let key = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        mapping.insert(key, palette.get(best).map_or([0; 3], |(rgb_p, _)| *rgb_p));
    }

    PaletteMapping {
        mapping,
        palette_len: palette.len() as u32,
        exact: false,
    }
}

/// Materializes an interleaved 8-bit sRGB [`ReducedFrame`] by applying
/// `mapping` across `rgb` in parallel stripes when an executor is supplied.
/// Bit-identical to serial remapping.
#[must_use]
pub fn materialize_reduced_rgb_with(
    rgb: &[u8],
    mapping: &PaletteMapping,
    executor: Option<&jpxl_encode::EncodeExecutor>,
) -> ReducedFrame {
    if mapping.exact {
        return ReducedFrame {
            rgb: rgb.to_vec(),
            palette_len: mapping.palette_len,
            exact: true,
        };
    }
    let pixels = rgb.len() / 3;
    let workers = executor
        .filter(|e| e.resources().parallel_groups())
        .map_or(1, |e| e.resources().threads.max(1));
    if workers <= 1 || pixels < 65_536 {
        let mut out = Vec::with_capacity(rgb.len());
        for px in rgb.chunks_exact(3) {
            let mapped = mapping.map_pixel([px[0], px[1], px[2]]);
            out.extend_from_slice(&mapped);
        }
        return ReducedFrame {
            rgb: out,
            palette_len: mapping.palette_len,
            exact: false,
        };
    }

    let mut out = vec![0u8; pixels * 3];
    let stripes = workers.min(8);
    let stripe_bytes = pixels.div_ceil(stripes) * 3;
    std::thread::scope(|scope| {
        for (si, dst_chunk) in out.chunks_mut(stripe_bytes).enumerate() {
            let lo = si * stripe_bytes;
            let src_chunk = &rgb[lo..lo + dst_chunk.len()];
            scope.spawn(move || {
                for (src_px, dst_px) in src_chunk.chunks_exact(3).zip(dst_chunk.chunks_exact_mut(3))
                {
                    let mapped = mapping.map_pixel([src_px[0], src_px[1], src_px[2]]);
                    dst_px[0] = mapped[0];
                    dst_px[1] = mapped[1];
                    dst_px[2] = mapped[2];
                }
            });
        }
    });
    ReducedFrame {
        rgb: out,
        palette_len: mapping.palette_len,
        exact: false,
    }
}

/// Reduces a frame to at most `k` colours over a prebuilt histogram.
///
/// Uses deterministic 3D Ward/Wu variance-minimizing splits over perceptual
/// fixed-point XYB, followed by [`LLOYD_ITERS`] deterministic weighted Lloyd
/// refinement steps and dominant-mode snapping so flat UI backgrounds and solid
/// glyph cores remain bit-exact.
#[must_use]
pub fn reduce_with_histogram(rgb: &[u8], histogram: &ColourHistogram, k: u32) -> ReducedFrame {
    let mapping = build_palette_mapping(histogram, k);
    materialize_reduced_rgb_with(rgb, &mapping, None)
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

    #[test]
    fn dominant_ui_background_is_locked_bit_exact() {
        // 5000 pixels of dark terminal background `[40, 44, 52]` surrounded by
        // dark shadows, bright text glyphs, and rare chromatic AA fringes.
        let bg = [40u8, 44, 52];
        let mut rgb = Vec::with_capacity(6000 * 3);
        for _ in 0..5000 {
            rgb.extend_from_slice(&bg);
        }
        for i in 0..200u8 {
            rgb.extend_from_slice(&[i, i, i]);
        }
        // Rare chromatic fringes that previously hijacked unweighted span().
        for i in 0..16u8 {
            rgb.extend_from_slice(&[255, i * 16, 0]);
            rgb.extend_from_slice(&[0, 255, i * 16]);
        }
        let reduced = reduce_to_k_colours(&rgb, 8, 1 << 16).expect("sparse");
        assert!(reduced.palette_len <= 8);
        // Every background pixel must remain bit-exact `[40, 44, 52]`.
        for px in reduced.rgb.chunks_exact(3).take(5000) {
            assert_eq!(
                px, &bg,
                "dominant UI background drifted from {bg:?} to {px:?}"
            );
        }
    }
}
