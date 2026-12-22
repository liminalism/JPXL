//! Forward palette transform (18181-1 H.6.4) — encode peer of the decoder inverse.
//!
//! Wave 1: exact colours only (`nb_deltas = 0`). Unique tuples become palette
//! entries; each pixel stores an index in `0..nb_colours`.

use std::collections::HashMap;

use super::Plane;
use crate::error::{EncodeError, Result};

/// Zero-allocation open-addressed map for fixed `1..=4`-channel `[i32; 4]`
/// colour tuples (eliminating 2–4M per-pixel `Vec` heap allocations and
/// SipHash calls on 1080p+ frames while preserving exact first-encounter
/// palette order).
struct FastTupleMap {
    keys: Vec<[i32; 4]>,
    vals: Vec<u32>,
    len: usize,
    mask: usize,
}

const EMPTY_VAL: u32 = u32::MAX;

#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size [i32; 4] key indexed by constant 0..4"
)]
impl FastTupleMap {
    fn with_capacity(cap: usize) -> Self {
        let slots = cap.saturating_mul(2).max(64).next_power_of_two();
        Self {
            keys: vec![[0; 4]; slots],
            vals: vec![EMPTY_VAL; slots],
            len: 0,
            mask: slots - 1,
        }
    }

    #[inline]
    fn hash(k: [i32; 4]) -> usize {
        let h0 = (k[0] as u32).wrapping_mul(0x9E37_79B9);
        let h1 = (k[1] as u32).wrapping_mul(0x85EB_CA6B);
        let h2 = (k[2] as u32).wrapping_mul(0xC2B2_AE35);
        let h3 = (k[3] as u32).wrapping_mul(0x27D4_EB2F);
        let mut h = h0 ^ h1.rotate_left(7) ^ h2.rotate_left(13) ^ h3.rotate_left(19);
        h ^= h >> 16;
        h.wrapping_mul(0x85EB_CA6B) as usize
    }

    fn grow(&mut self) {
        let new_slots = self.keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.keys, vec![[0; 4]; new_slots]);
        let old_vals = std::mem::replace(&mut self.vals, vec![EMPTY_VAL; new_slots]);
        self.mask = new_slots - 1;
        for (k, v) in old_keys.into_iter().zip(old_vals) {
            if v != EMPTY_VAL {
                let mut i = Self::hash(k) & self.mask;
                while self.vals.get(i).copied().unwrap_or(EMPTY_VAL) != EMPTY_VAL {
                    i = (i + 1) & self.mask;
                }
                if let (Some(ks), Some(vs)) = (self.keys.get_mut(i), self.vals.get_mut(i)) {
                    *ks = k;
                    *vs = v;
                }
            }
        }
    }

    #[inline]
    fn get(&self, key: [i32; 4]) -> Option<u32> {
        let mut i = Self::hash(key) & self.mask;
        loop {
            let v = self.vals.get(i).copied().unwrap_or(EMPTY_VAL);
            if v == EMPTY_VAL {
                return None;
            }
            if self.keys.get(i).copied() == Some(key) {
                return Some(v);
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: [i32; 4], val: u32) {
        debug_assert!(val != EMPTY_VAL);
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut i = Self::hash(key) & self.mask;
        loop {
            let v = self.vals.get(i).copied().unwrap_or(EMPTY_VAL);
            if v == EMPTY_VAL {
                if let (Some(ks), Some(vs)) = (self.keys.get_mut(i), self.vals.get_mut(i)) {
                    *ks = key;
                    *vs = val;
                    self.len += 1;
                }
                return;
            }
            if self.keys.get(i).copied() == Some(key) {
                if let Some(vs) = self.vals.get_mut(i) {
                    *vs = val;
                }
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Historical default cap on explicit palette size for [`try_exact_palette`]
/// (fits `U32(u(8), …)` first arm).
pub const MAX_PALETTE_COLOURS: u32 = 256;

/// Full 18181-1 H.6.1 `nb_colours` wire ceiling (`5376 + 65535`).
pub const MAX_SPEC_PALETTE_COLOURS: u32 = 70_911;

/// Table H.7 parameters written for `kPalette`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaletteParams {
    /// First affected channel in the pre-transform list.
    pub begin_c: u32,
    /// Number of channels covered.
    pub num_c: u32,
    /// Explicit palette entries.
    pub nb_colours: u32,
    /// Always 0 in wave 1.
    pub nb_deltas: u32,
    /// Unused when `nb_deltas == 0`; written as 0.
    pub d_pred: u32,
}

/// Result of a forward exact-colour palette.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteForward {
    /// Wire parameters.
    pub params: PaletteParams,
    /// Meta-channel samples: width `nb_colours`, height `num_c`,
    /// layout `data[c * nb_colours + colour]`.
    pub meta: Plane,
    /// Index channel: one sample per pixel of the original geometry.
    pub index: Plane,
    /// Original frame width.
    pub width: u32,
    /// Original frame height.
    pub height: u32,
}

/// Builds an exact-colour palette over `planes[begin..begin+num_c]`.
///
/// Returns [`None`] when the unique colour count is 0 or exceeds
/// [`MAX_PALETTE_COLOURS`] (caller keeps the non-palette path).
///
/// # Errors
///
/// [`EncodeError::SampleCountMismatch`] if planes disagree in length;
/// [`EncodeError::Unsupported`] if `num_c` is zero or planes are missing.
pub fn try_exact_palette(
    width: u32,
    height: u32,
    planes: &[Plane],
    begin_c: usize,
    num_c: usize,
) -> Result<Option<PaletteForward>> {
    try_exact_palette_up_to(
        width,
        height,
        planes,
        begin_c,
        num_c,
        MAX_PALETTE_COLOURS,
        false,
    )
}

/// Builds an exact-colour palette over `planes[begin..begin+num_c]` with an
/// explicit `max_colours` bound (`<= MAX_SPEC_PALETTE_COLOURS`) and optional
/// lexicographic colour-tuple sorting so adjacent colours receive adjacent
/// indices and compress smoothly in both `meta` and `index`.
///
/// # Errors
///
/// As [`try_exact_palette`].
pub fn try_exact_palette_up_to(
    width: u32,
    height: u32,
    planes: &[Plane],
    begin_c: usize,
    num_c: usize,
    max_colours: u32,
    sort_colours: bool,
) -> Result<Option<PaletteForward>> {
    if num_c == 0 {
        return Err(EncodeError::unsupported("palette with num_c = 0", "H.6.4"));
    }
    let max_colours = max_colours.min(MAX_SPEC_PALETTE_COLOURS);
    if max_colours == 0 {
        return Ok(None);
    }
    let end = begin_c
        .checked_add(num_c)
        .ok_or_else(|| EncodeError::unsupported("palette channel range overflows", "H.6.4"))?;
    if end > planes.len() {
        return Err(EncodeError::unsupported(
            "palette over more channels than exist",
            "H.6.4",
        ));
    }
    let expected = (width as usize).saturating_mul(height as usize);
    for plane in planes.iter().take(end).skip(begin_c) {
        if plane.len() != expected {
            return Err(EncodeError::SampleCountMismatch {
                expected: expected as u64,
                found: plane.len() as u64,
            });
        }
    }

    let mut colours: Vec<Vec<i32>> = Vec::new();
    let mut index = vec![0i32; expected];

    if num_c <= 4 {
        let mut lookup =
            FastTupleMap::with_capacity(usize::try_from(max_colours.min(4096)).unwrap_or(4096));
        let p0 = planes.get(begin_c).map_or(&[][..], Vec::as_slice);
        let p1 = if num_c > 1 {
            planes.get(begin_c + 1).map_or(&[][..], Vec::as_slice)
        } else {
            &[]
        };
        let p2 = if num_c > 2 {
            planes.get(begin_c + 2).map_or(&[][..], Vec::as_slice)
        } else {
            &[]
        };
        let p3 = if num_c > 3 {
            planes.get(begin_c + 3).map_or(&[][..], Vec::as_slice)
        } else {
            &[]
        };
        let mut colours_fixed: Vec<[i32; 4]> = Vec::new();
        for (pix, slot) in index.iter_mut().enumerate() {
            let key = [
                p0.get(pix).copied().unwrap_or(0),
                p1.get(pix).copied().unwrap_or(0),
                p2.get(pix).copied().unwrap_or(0),
                p3.get(pix).copied().unwrap_or(0),
            ];
            let colour_id = if let Some(id) = lookup.get(key) {
                id
            } else {
                let next_id = u32::try_from(colours_fixed.len()).unwrap_or(u32::MAX);
                if next_id >= max_colours {
                    return Ok(None);
                }
                lookup.insert(key, next_id);
                colours_fixed.push(key);
                next_id
            };
            *slot = i32::try_from(colour_id).unwrap_or(0);
        }
        colours = colours_fixed
            .into_iter()
            .map(|k| k.get(..num_c).unwrap_or(&[]).to_vec())
            .collect();
    } else {
        let mut lookup: HashMap<Vec<i32>, u32> = HashMap::new();
        for (pix, slot) in index.iter_mut().enumerate() {
            let mut tuple = Vec::with_capacity(num_c);
            for c in 0..num_c {
                let sample = planes
                    .get(begin_c + c)
                    .and_then(|p| p.get(pix))
                    .copied()
                    .unwrap_or(0);
                tuple.push(sample);
            }
            let colour_id = if let Some(&id) = lookup.get(&tuple) {
                id
            } else {
                let next_id = u32::try_from(colours.len()).unwrap_or(u32::MAX);
                if next_id >= max_colours {
                    return Ok(None);
                }
                lookup.insert(tuple.clone(), next_id);
                colours.push(tuple);
                next_id
            };
            *slot = i32::try_from(colour_id).unwrap_or(0);
        }
    }

    let nb_colours = u32::try_from(colours.len()).unwrap_or(0);
    if nb_colours == 0 {
        return Ok(None);
    }

    if sort_colours && colours.len() > 1 {
        let mut order: Vec<usize> = (0..colours.len()).collect();
        order.sort_by(|&a, &b| {
            let ta = colours.get(a).map_or(&[][..], Vec::as_slice);
            let tb = colours.get(b).map_or(&[][..], Vec::as_slice);
            // Order by approximate luminance sum first for 3-channel palettes,
            // then lexicographically by tuple components.
            let key_a: i64 = if ta.len() == 3 {
                i64::from(ta.first().copied().unwrap_or(0)) * 2
                    + i64::from(ta.get(1).copied().unwrap_or(0)) * 5
                    + i64::from(ta.get(2).copied().unwrap_or(0))
            } else {
                i64::from(ta.first().copied().unwrap_or(0))
            };
            let key_b: i64 = if tb.len() == 3 {
                i64::from(tb.first().copied().unwrap_or(0)) * 2
                    + i64::from(tb.get(1).copied().unwrap_or(0)) * 5
                    + i64::from(tb.get(2).copied().unwrap_or(0))
            } else {
                i64::from(tb.first().copied().unwrap_or(0))
            };
            key_a.cmp(&key_b).then_with(|| ta.cmp(tb))
        });
        let mut remap = vec![0i32; colours.len()];
        let mut sorted_colours = Vec::with_capacity(colours.len());
        for (new_id, &old_id) in order.iter().enumerate() {
            if let Some(slot) = remap.get_mut(old_id) {
                *slot = i32::try_from(new_id).unwrap_or(0);
            }
            if let Some(t) = colours.get(old_id) {
                sorted_colours.push(t.clone());
            }
        }
        for slot in &mut index {
            if let Ok(old_usize) = usize::try_from(*slot)
                && let Some(&mapped) = remap.get(old_usize)
            {
                *slot = mapped;
            }
        }
        colours = sorted_colours;
    }

    // Meta: width = nb_colours, height = num_c.
    let mut meta = vec![0i32; (nb_colours as usize).saturating_mul(num_c)];
    for (colour_id, tuple) in colours.iter().enumerate() {
        for (c, &sample) in tuple.iter().enumerate() {
            let at = c
                .saturating_mul(nb_colours as usize)
                .saturating_add(colour_id);
            if let Some(slot) = meta.get_mut(at) {
                *slot = sample;
            }
        }
    }

    Ok(Some(PaletteForward {
        params: PaletteParams {
            begin_c: u32::try_from(begin_c).unwrap_or(0),
            num_c: u32::try_from(num_c).unwrap_or(0),
            nb_colours,
            nb_deltas: 0,
            d_pred: 0,
        },
        meta,
        index,
        width,
        height,
    }))
}

/// Built-in 72-entry 3-channel delta table `kDeltaPalette` (18181-1 §H.6.4).
pub const DELTA_PALETTE_72: [[i32; 3]; 72] = [
    [0, 0, 0],
    [4, 4, 4],
    [11, 0, 0],
    [0, 0, -13],
    [0, -12, 0],
    [-10, -10, -10],
    [-18, -18, -18],
    [-27, -27, -27],
    [-18, -18, 0],
    [0, 0, -32],
    [-32, 0, 0],
    [-37, -37, -37],
    [0, -32, -32],
    [24, 24, 45],
    [50, 50, 50],
    [-45, -24, -24],
    [-24, -45, -45],
    [0, -24, -24],
    [-34, -34, 0],
    [-24, 0, -24],
    [-45, -45, -24],
    [64, 64, 64],
    [-32, 0, -32],
    [0, -32, 0],
    [-32, 0, 32],
    [-24, -45, -24],
    [45, 24, 45],
    [24, -24, -45],
    [-45, -24, 24],
    [80, 80, 80],
    [64, 0, 0],
    [0, 0, -64],
    [0, -64, -64],
    [-24, -24, 45],
    [96, 96, 96],
    [64, 64, 0],
    [45, -24, -24],
    [34, -34, 0],
    [112, 112, 112],
    [24, -45, -45],
    [45, 45, -24],
    [0, -32, 32],
    [24, -24, 45],
    [0, 96, 96],
    [45, -24, 24],
    [24, -45, -24],
    [-24, -45, 24],
    [0, -64, 0],
    [96, 0, 0],
    [128, 128, 128],
    [64, 0, 64],
    [144, 144, 144],
    [96, 96, 0],
    [-36, -36, 36],
    [45, -24, -45],
    [45, -45, -24],
    [0, 0, -96],
    [0, 128, 128],
    [0, 96, 0],
    [45, 24, -45],
    [-128, 0, 0],
    [24, -45, 24],
    [-45, 24, -45],
    [64, 0, -64],
    [64, -64, -64],
    [96, 0, 96],
    [45, -45, 24],
    [24, 45, -45],
    [64, 64, -64],
    [128, 128, 0],
    [0, 0, -128],
    [-24, 45, -45],
];

/// Builds a lossless §H.6.4 `DeltaPalette` (`nb_deltas = 0`, `d_pred = 5`
/// `Gradient`, negative `kDeltaPalette` indices `-1..=-143`, plus static
/// fallback colours `0..nb_colours`) over `planes[begin_c..begin_c + num_c]`.
///
/// Under §H.6.4 (`is_delta = (index < nb_deltas)`), negative indices always
/// satisfy `index < 0 <= nb_deltas`:
/// * `index = -1` folds to `kDeltaPalette[0] = [0, 0, 0]`, giving an exact
///   zero-delta causal `Gradient` prediction at zero palette-entry cost for any
///   channel count (`1..=4`) and bit depth (`1..=24`).
/// * `index = -2..=-143` (for 3-channel images) decodes all 142 signed
///   transition deltas of `kDeltaPalette` (scaled by `1 << (min(bps, 24) - 8)`
///   above 8-bit) plus `prediction(x, y, d_pred)`.
/// * `index = 0..nb_colours` (`is_delta = false`) stores exact static fallback
///   colours in `meta` for arbitrary transitions or UI accents outside
///   `kDeltaPalette`.
///
/// Keeping `nb_deltas == 0` avoids the 18181-1:2022 (`meta.width = nb_colours +
/// nb_deltas`) vs 18181-1:2024 (`meta.width = nb_colours`) edition discrepancy
/// across external decoders (matching the official `delta_palette` conformance
/// stream).
///
/// # Errors
///
/// As [`try_exact_palette`].
#[allow(
    clippy::indexing_slicing,
    reason = "fixed-size [T; 4] arrays indexed by c < num_c <= 4"
)]
pub fn try_delta_palette(
    width: u32,
    height: u32,
    planes: &[Plane],
    begin_c: usize,
    num_c: usize,
    bits_per_sample: u32,
    max_colours: u32,
) -> Result<Option<PaletteForward>> {
    if num_c == 0 {
        return Err(EncodeError::unsupported(
            "delta palette with num_c = 0",
            "H.6.4",
        ));
    }
    if bits_per_sample == 0 || bits_per_sample > 24 {
        return Ok(None);
    }
    let max_colours = max_colours.min(MAX_SPEC_PALETTE_COLOURS);
    let end = begin_c
        .checked_add(num_c)
        .ok_or_else(|| EncodeError::unsupported("palette channel range overflows", "H.6.4"))?;
    if end > planes.len() {
        return Err(EncodeError::unsupported(
            "palette over more channels than exist",
            "H.6.4",
        ));
    }
    let w_usize = width as usize;
    let expected = w_usize.saturating_mul(height as usize);
    for plane in planes.iter().take(end).skip(begin_c) {
        if plane.len() != expected {
            return Err(EncodeError::SampleCountMismatch {
                expected: expected as u64,
                found: plane.len() as u64,
            });
        }
    }

    // Lookup into H.6.4's built-in signed `kDeltaPalette` (`-2..=-143`) for
    // 3-channel images (`-1` is handled directly as the universal zero delta).
    let mut builtin_lookup: HashMap<[i32; 3], i32> = HashMap::new();
    if num_c == 3 {
        let shift = bits_per_sample.min(24).saturating_sub(8);
        for raw_neg in 2..=143i32 {
            let neg_index = -raw_neg;
            let folded = usize::try_from((raw_neg - 1) % 143).unwrap_or(0);
            let row = (folded + 1) >> 1;
            if let Some(&base) = DELTA_PALETTE_72.get(row) {
                let signed = if (folded & 1) == 0 {
                    [-base[0], -base[1], -base[2]]
                } else {
                    base
                };
                let scaled = [signed[0] << shift, signed[1] << shift, signed[2] << shift];
                if scaled != [0, 0, 0] {
                    builtin_lookup.entry(scaled).or_insert(neg_index);
                }
            }
        }
    }

    let mut colours: Vec<Vec<i32>> = Vec::new();
    let mut index = vec![0i32; expected];
    let mut any_delta = false;

    if num_c <= 4 {
        let mut builtin_fast = FastTupleMap::with_capacity(256);
        for (&k, &neg_id) in &builtin_lookup {
            // Store `-neg_id` as positive `u32` (never collides with `EMPTY_VAL`).
            if let Ok(pos) = u32::try_from(-neg_id) {
                builtin_fast.insert([k[0], k[1], k[2], 0], pos);
            }
        }
        let mut colour_lookup =
            FastTupleMap::with_capacity(usize::try_from(max_colours.min(4096)).unwrap_or(4096));
        let mut colours_fixed: Vec<[i32; 4]> = Vec::new();
        let ch_planes: [&[i32]; 4] = core::array::from_fn(|c| {
            if c < num_c {
                planes.get(begin_c + c).map_or(&[][..], Vec::as_slice)
            } else {
                &[]
            }
        });
        for y in 0..height {
            let yu = y as usize;
            let row_base = yu * w_usize;
            for x in 0..width {
                let xu = x as usize;
                let pix = row_base + xu;
                let mut sample_key = [0i32; 4];
                let mut delta_key = [0i32; 4];
                let mut all_zero = true;
                for c in 0..num_c {
                    let plane = ch_planes[c];
                    let cur_val = plane.get(pix).copied().unwrap_or(0);
                    sample_key[c] = cur_val;
                    let pred: i64 = if x == 0 && y == 0 {
                        0
                    } else if y == 0 {
                        i64::from(plane.get(pix - 1).copied().unwrap_or(0))
                    } else if x == 0 {
                        i64::from(plane.get(pix - w_usize).copied().unwrap_or(0))
                    } else {
                        let w_val = i64::from(plane.get(pix - 1).copied().unwrap_or(0));
                        let n_val = i64::from(plane.get(pix - w_usize).copied().unwrap_or(0));
                        let nw_val = i64::from(plane.get(pix - w_usize - 1).copied().unwrap_or(0));
                        (w_val + n_val - nw_val).clamp(w_val.min(n_val), w_val.max(n_val))
                    };
                    let diff = i64::from(cur_val) - pred;
                    let diff_i32 =
                        i32::try_from(diff).map_err(|_| EncodeError::ValueOutOfRange {
                            what: "delta palette residual",
                            value: diff,
                        })?;
                    delta_key[c] = diff_i32;
                    if diff_i32 != 0 {
                        all_zero = false;
                    }
                }

                let idx_val = if all_zero {
                    any_delta = true;
                    -1
                } else if num_c == 3
                    && let Some(pos) =
                        builtin_fast.get([delta_key[0], delta_key[1], delta_key[2], 0])
                {
                    any_delta = true;
                    -i32::try_from(pos).unwrap_or(0)
                } else if let Some(id) = colour_lookup.get(sample_key) {
                    i32::try_from(id).unwrap_or(0)
                } else {
                    let next_id = u32::try_from(colours_fixed.len()).unwrap_or(u32::MAX);
                    if next_id >= max_colours {
                        return Ok(None);
                    }
                    colour_lookup.insert(sample_key, next_id);
                    colours_fixed.push(sample_key);
                    i32::try_from(next_id).unwrap_or(0)
                };
                if let Some(slot) = index.get_mut(pix) {
                    *slot = idx_val;
                }
            }
        }
        colours = colours_fixed
            .into_iter()
            .map(|k| k.get(..num_c).unwrap_or(&[]).to_vec())
            .collect();
    } else {
        let mut colour_lookup: HashMap<Vec<i32>, i32> = HashMap::new();
        for y in 0..height {
            let yu = y as usize;
            for x in 0..width {
                let xu = x as usize;
                let pix = yu * w_usize + xu;
                let mut sample_tuple = Vec::with_capacity(num_c);
                let mut delta_tuple = Vec::with_capacity(num_c);
                for c in 0..num_c {
                    let Some(plane) = planes.get(begin_c + c) else {
                        continue;
                    };
                    let cur_val = plane.get(pix).copied().unwrap_or(0);
                    sample_tuple.push(cur_val);
                    let at = |px: u32, py: u32| -> i64 {
                        plane
                            .get((py as usize) * w_usize + (px as usize))
                            .map_or(0, |&v| i64::from(v))
                    };
                    let pred = super::predict_at(&at, x, y, width, super::Predictor::Gradient);
                    let diff = i64::from(cur_val) - pred;
                    let diff_i32 =
                        i32::try_from(diff).map_err(|_| EncodeError::ValueOutOfRange {
                            what: "delta palette residual",
                            value: diff,
                        })?;
                    delta_tuple.push(diff_i32);
                }

                let idx_val = if delta_tuple.iter().all(|&d| d == 0) {
                    any_delta = true;
                    -1
                } else if let &[d0, d1, d2] = delta_tuple.as_slice()
                    && let Some(&neg_id) = builtin_lookup.get(&[d0, d1, d2])
                {
                    any_delta = true;
                    neg_id
                } else if let Some(&id) = colour_lookup.get(&sample_tuple) {
                    id
                } else {
                    let next_id = u32::try_from(colours.len()).unwrap_or(u32::MAX);
                    if next_id >= max_colours {
                        return Ok(None);
                    }
                    let id_i32 = i32::try_from(next_id).unwrap_or(0);
                    colour_lookup.insert(sample_tuple.clone(), id_i32);
                    colours.push(sample_tuple);
                    id_i32
                };
                if let Some(slot) = index.get_mut(pix) {
                    *slot = idx_val;
                }
            }
        }
    }

    if !any_delta {
        return Ok(None);
    }

    if colours.len() > 1 {
        let mut order: Vec<usize> = (0..colours.len()).collect();
        order.sort_by(|&a, &b| colours.get(a).cmp(&colours.get(b)));
        let mut remap = vec![0i32; colours.len()];
        let mut sorted_colours = Vec::with_capacity(colours.len());
        for (new_id, &old_id) in order.iter().enumerate() {
            if let Some(slot) = remap.get_mut(old_id) {
                *slot = i32::try_from(new_id).unwrap_or(0);
            }
            if let Some(c) = colours.get(old_id) {
                sorted_colours.push(c.clone());
            }
        }
        colours = sorted_colours;
        for slot in &mut index {
            if *slot >= 0
                && let Ok(old_u) = usize::try_from(*slot)
                && let Some(&new_id) = remap.get(old_u)
            {
                *slot = new_id;
            }
        }
    }

    let nb_colours = u32::try_from(colours.len()).unwrap_or(0);
    let mut meta = vec![0i32; (nb_colours as usize).saturating_mul(num_c)];
    for (col_id, tuple) in colours.iter().enumerate() {
        for (c, &sample) in tuple.iter().enumerate() {
            let at = c.saturating_mul(nb_colours as usize).saturating_add(col_id);
            if let Some(slot) = meta.get_mut(at) {
                *slot = sample;
            }
        }
    }

    Ok(Some(PaletteForward {
        params: PaletteParams {
            begin_c: u32::try_from(begin_c).unwrap_or(0),
            num_c: u32::try_from(num_c).unwrap_or(0),
            nb_colours,
            nb_deltas: 0,
            d_pred: super::Predictor::Gradient.index(),
        },
        meta,
        index,
        width,
        height,
    }))
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    #[test]
    fn constant_rgb_is_one_colour() {
        let w = 4u32;
        let h = 3u32;
        let n = (w * h) as usize;
        let planes = vec![vec![10i32; n], vec![20i32; n], vec![30i32; n]];
        let fwd = try_exact_palette(w, h, &planes, 0, 3)
            .expect("ok")
            .expect("palette");
        assert_eq!(fwd.params.nb_colours, 1);
        assert_eq!(fwd.meta, vec![10, 20, 30]);
        assert!(fwd.index.iter().all(|&i| i == 0));
    }

    #[test]
    fn two_colours_map_correctly() {
        let w = 2u32;
        let h = 2u32;
        // Checker: (0,0)/(1,1) = black, (1,0)/(0,1) = white on gray.
        let mut y = vec![0i32; 4];
        y[1] = 255;
        y[2] = 255;
        let planes = vec![y];
        let fwd = try_exact_palette(w, h, &planes, 0, 1)
            .expect("ok")
            .expect("palette");
        assert_eq!(fwd.params.nb_colours, 2);
        assert_eq!(fwd.meta, vec![0, 255]);
        assert_eq!(fwd.index, vec![0, 1, 1, 0]);
    }

    #[test]
    fn too_many_unique_colours_returns_none() {
        let w = 32u32;
        let h = 32u32;
        let n = (w * h) as usize;
        // Every pixel a distinct gray → 1024 > 256.
        let plane: Plane = (0..n).map(|i| i as i32).collect();
        let got = try_exact_palette(w, h, &[plane], 0, 1).expect("ok");
        assert!(got.is_none());
    }

    #[test]
    fn delta_palette_encodes_k_delta_palette_steps_and_static_accents() {
        let (w, h) = (16u32, 16u32);
        let mut planes = vec![vec![0i32; (w * h) as usize]; 3];
        for y in 0..h {
            let mut cur = [32i32, 64, 96];
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if x == 0 && y == 0 {
                    cur = [210, 40, 80];
                } else {
                    let step = if (x + y) % 2 == 0 { 4 } else { -4 };
                    cur = [cur[0] + step, cur[1] + step, cur[2] + step];
                }
                for c in 0..3 {
                    planes[c][idx] = cur[c];
                }
            }
        }
        let fwd = try_delta_palette(w, h, &planes, 0, 3, 8, 32)
            .expect("ok")
            .expect("delta palette");
        assert_eq!(fwd.params.nb_deltas, 0);
        assert_eq!(fwd.params.d_pred, super::super::Predictor::Gradient.index());
        assert!(fwd.index.iter().any(|&i| i < -1));
    }
}
