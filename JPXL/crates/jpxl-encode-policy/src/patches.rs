//! Clean-room §K.3 `Patches` dictionary extraction and residual subtraction.
//!
//! Scans high-contrast `8x8` XYB tiles for recurring glyphs, UI icons, and
//! sharp repeated motifs (`>= 3` occurrences within a tight XYB tolerance),
//! packs them into a single `kReferenceOnly` `PatchReference` atlas (`slot = 0`),
//! quantizes the atlas through `PatchReference::quantize_xyb_default()` to obtain
//! the exact samples a conforming decoder will add in §K.3, and subtracts those
//! reconstructed samples from the VarDCT input frame (`PatchBlendMode::Add`).

use std::collections::BTreeMap;

use jpxl_core::patches::{
    PatchBlendMode, PatchBlending, PatchEntry, PatchPlacement, PatchReference,
};

use crate::error::Result;
use crate::source::PreparedFrame;

/// Tile side in samples (`8x8` aligned with VarDCT atoms).
const PATCH_DIM: u32 = 8;

/// Minimum occurrences required before a recurring `8x8` tile pays for its
/// `kReferenceOnly` Modular atlas footprint and §K.3.1 placement tokens.
const MIN_OCCURRENCES: usize = 3;

/// Maximum distinct `8x8` templates packed into the reference atlas.
const MAX_TEMPLATES: usize = 64;

/// Minimum Y-channel dynamic range (`max - min` in XYB Y) for a tile to be
/// eligible for dictionary extraction; flat regions already compress near zero
/// bits in VarDCT LF/HF.
const MIN_DYNAMIC_RANGE_Y: f32 = 0.05;

/// Maximum per-sample XYB error allowed between an occurrence and its template
/// prototype so `Add` subtraction leaves a near-zero smooth residual.
const MAX_MATCH_DIFF_XYB: f32 = 0.008;

/// Coarse hash key for bucketing near-identical `8x8` XYB tiles.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TileKey([i16; 64]);

/// Prototype `8x8` XYB samples and their `(x0, y0)` occurrence list.
type PatchTemplate = ([[f32; 64]; 3], Vec<(u32, u32)>);

fn tile_xyb(frame: &PreparedFrame, x0: u32, y0: u32) -> [[f32; 64]; 3] {
    let w = frame.width();
    let mut out = [[0.0f32; 64]; 3];
    let xyb = frame.xyb();
    for dy in 0..PATCH_DIM {
        for dx in 0..PATCH_DIM {
            let idx = (dy * PATCH_DIM + dx) as usize;
            if let Some(sx) = out[0].get_mut(idx) {
                *sx = xyb.x.at(x0 + dx, y0 + dy, w).unwrap_or(0.0);
            }
            if let Some(sy) = out[1].get_mut(idx) {
                *sy = xyb.y.at(x0 + dx, y0 + dy, w).unwrap_or(0.0);
            }
            if let Some(sb) = out[2].get_mut(idx) {
                *sb = xyb.b.at(x0 + dx, y0 + dy, w).unwrap_or(0.0);
            }
        }
    }
    out
}

fn make_key(tile: &[[f32; 64]; 3]) -> Option<TileKey> {
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut key = [0i16; 64];
    for (slot, &yv) in key.iter_mut().zip(tile[1].iter()) {
        min_y = min_y.min(yv);
        max_y = max_y.max(yv);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "clamped into i16 range before cast"
        )]
        {
            *slot = (yv * 128.0).round().clamp(-16_384.0, 16_384.0) as i16;
        }
    }
    if max_y - min_y < MIN_DYNAMIC_RANGE_Y {
        return None;
    }
    Some(TileKey(key))
}

fn tiles_match(a: &[[f32; 64]; 3], b: &[[f32; 64]; 3]) -> bool {
    for c in 0..3 {
        let Some(pa) = a.get(c) else {
            return false;
        };
        let Some(pb) = b.get(c) else {
            return false;
        };
        for (&va, &vb) in pa.iter().zip(pb.iter()) {
            if (va - vb).abs() > MAX_MATCH_DIFF_XYB {
                return false;
            }
        }
    }
    true
}

/// Extracts recurring high-contrast `8x8` tiles into a `PatchReference` (`slot = 0`)
/// and returns `(residual_frame, reference_atlas, patch_entries)` when at least
/// one template occurs `>= 3` times. Returns `Ok(None)` on ordinary continuous-tone
/// photographs with no recurring high-contrast motifs.
pub fn extract_patches_for_frame(
    frame: &PreparedFrame,
) -> Result<Option<(PreparedFrame, PatchReference, Vec<PatchEntry>)>> {
    let (width, height) = (frame.width(), frame.height());
    if width < PATCH_DIM * 2 || height < PATCH_DIM * 2 {
        return Ok(None);
    }

    let cols = width / PATCH_DIM;
    let rows = height / PATCH_DIM;
    // Deterministic bucket map: `TileKey -> Vec<(prototype_xyb, Vec<(x0, y0)>)>`.
    let mut buckets: BTreeMap<TileKey, Vec<PatchTemplate>> = BTreeMap::new();

    for ty in 0..rows {
        for tx in 0..cols {
            let x0 = tx * PATCH_DIM;
            let y0 = ty * PATCH_DIM;
            let tile = tile_xyb(frame, x0, y0);
            let Some(key) = make_key(&tile) else {
                continue;
            };
            let entry = buckets.entry(key).or_default();
            let mut matched = false;
            for (proto, positions) in entry.iter_mut() {
                if tiles_match(proto, &tile) {
                    positions.push((x0, y0));
                    matched = true;
                    break;
                }
            }
            if !matched && entry.len() < 4 {
                entry.push((tile, vec![(x0, y0)]));
            }
        }
    }

    let mut templates: Vec<PatchTemplate> = buckets
        .into_values()
        .flatten()
        .filter(|(_, positions)| positions.len() >= MIN_OCCURRENCES)
        .collect();
    if templates.is_empty() {
        return Ok(None);
    }

    // Rank by occurrence count descending, tie-breaking by first `(y0, x0)` in raster order.
    templates.sort_by(|a, b| {
        b.1.len().cmp(&a.1.len()).then_with(|| {
            let fa = a.1.first().copied().unwrap_or((0, 0));
            let fb = b.1.first().copied().unwrap_or((0, 0));
            (fa.1, fa.0).cmp(&(fb.1, fb.0))
        })
    });
    templates.truncate(MAX_TEMPLATES);

    let count = u32::try_from(templates.len()).unwrap_or(1);
    let atlas_cols = count.min(8);
    let atlas_rows = count.div_ceil(atlas_cols);
    let atlas_w = atlas_cols * PATCH_DIM;
    let atlas_h = atlas_rows * PATCH_DIM;
    let atlas_cells = (atlas_w as usize).saturating_mul(atlas_h as usize);
    let mut atlas_xyb: [Vec<f32>; 3] = [
        vec![0.0f32; atlas_cells],
        vec![0.0f32; atlas_cells],
        vec![0.0f32; atlas_cells],
    ];

    for (idx, (proto, _)) in templates.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let ax0 = (idx_u32 % atlas_cols) * PATCH_DIM;
        let ay0 = (idx_u32 / atlas_cols) * PATCH_DIM;
        for dy in 0..PATCH_DIM {
            for dx in 0..PATCH_DIM {
                let src_i = (dy * PATCH_DIM + dx) as usize;
                let dst_i = ((ay0 + dy) * atlas_w + (ax0 + dx)) as usize;
                for c in 0..3 {
                    if let (Some(dst), Some(&val)) = (
                        atlas_xyb.get_mut(c).and_then(|p| p.get_mut(dst_i)),
                        proto.get(c).and_then(|p| p.get(src_i)),
                    ) {
                        *dst = val;
                    }
                }
            }
        }
    }

    let num_extra = usize::from(frame.extra_alpha().is_some());
    let extra_atlas: Vec<Vec<f32>> = (0..num_extra).map(|_| vec![0.0f32; atlas_cells]).collect();

    let atlas = PatchReference {
        slot: 0,
        width: atlas_w,
        height: atlas_h,
        planes: atlas_xyb,
        extra: extra_atlas,
    };
    let (_, recon_atlas) = atlas.quantize_xyb_default();

    let mut res_x = frame.xyb().x.samples().to_vec();
    let mut res_y = frame.xyb().y.samples().to_vec();
    let mut res_b = frame.xyb().b.samples().to_vec();

    let mut entries = Vec::with_capacity(templates.len());
    for (idx, (_, positions)) in templates.into_iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let ax0 = (idx_u32 % atlas_cols) * PATCH_DIM;
        let ay0 = (idx_u32 / atlas_cols) * PATCH_DIM;

        let mut blending = Vec::with_capacity(1 + num_extra);
        blending.push(PatchBlending {
            mode: PatchBlendMode::Add,
            alpha_channel: 0,
            clamp: false,
        });
        for _ in 0..num_extra {
            blending.push(PatchBlending {
                mode: PatchBlendMode::None,
                alpha_channel: 0,
                clamp: false,
            });
        }

        let mut placements = Vec::with_capacity(positions.len());
        for (px0, py0) in positions {
            for dy in 0..PATCH_DIM {
                for dx in 0..PATCH_DIM {
                    let a_idx = ((ay0 + dy) * atlas_w + (ax0 + dx)) as usize;
                    let f_idx = ((py0 + dy) * width + (px0 + dx)) as usize;
                    if let (Some(rx), Some(&ax)) =
                        (res_x.get_mut(f_idx), recon_atlas.planes[0].get(a_idx))
                    {
                        *rx -= ax;
                    }
                    if let (Some(ry), Some(&ay)) =
                        (res_y.get_mut(f_idx), recon_atlas.planes[1].get(a_idx))
                    {
                        *ry -= ay;
                    }
                    if let (Some(rb), Some(&ab)) =
                        (res_b.get_mut(f_idx), recon_atlas.planes[2].get(a_idx))
                    {
                        *rb -= ab;
                    }
                }
            }
            placements.push(PatchPlacement {
                x: px0,
                y: py0,
                blending: blending.clone(),
            });
        }

        entries.push(PatchEntry {
            ref_slot: 0,
            x0: ax0,
            y0: ay0,
            width: PATCH_DIM,
            height: PATCH_DIM,
            positions: placements,
        });
    }

    let residual_frame = frame.replace_xyb(res_x, res_y, res_b)?;
    Ok(Some((residual_frame, atlas, entries)))
}
