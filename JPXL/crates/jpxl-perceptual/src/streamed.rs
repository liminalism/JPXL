//! The banded candidate-side moment pipeline (Phase S2, exact variant).
//!
//! [`channel_terms`] produces exactly what the former full-plane walk
//! produced — every channel's pooled terms at one scale — without ever
//! materialising a full-frame moment plane. The moment maps (the candidate's
//! blurred mean, second moment and cross moment, plus the source's two when
//! the reference retains only planes) exist as rings of 32-row batches:
//!
//! ```text
//! superstep s:   horizontal blur of batch s      → temp ring (4 slots)
//!                vertical recursion emits batch s−2 → out ring (2 slots)
//!                pooling folds batch s−3          → per-channel sums
//! ```
//!
//! The three stages of one superstep touch three different batches, so they
//! are independent items of a single executor fan-out; the pipeline keeps
//! every worker busy while each stage's arithmetic stays in its original
//! order. Bit-identity with the full-plane walk is by construction:
//!
//! * the horizontal pass already ran per fixed 32-row band
//!   ([`crate::bands::BAND_ROWS`]), and these are the same bands;
//! * the vertical recursion is per column in `f64`; the per-strip state now
//!   persists across batches instead of walking a full plane, visiting the
//!   same rows in the same order ([`crate::blur`]'s own documented
//!   partition-independence);
//! * pooling folds the same 32-row band partials in the same band order.
//!
//! The candidate's positive-XYB planes and the retained reference are the
//! only full frames left; everything between them is `O(width)` state.

use crate::bands::{BAND_ROWS, Handoff, band_count, band_of};
use crate::blur::{
    BlurInput, DisjointColumns, RADIUS, STRIP, StripState, horizontal_band,
    horizontal_band_plane_and_square, vertical_row,
};
use crate::executor::BandExecutor;
use crate::pool::{ChannelTerms, MapSums, MomentBands, accumulate_band};
use crate::reference::{ReferenceRetention, ReferenceScale};

/// Maps streamed per channel when the reference retains its moments.
const CANDIDATE_MAPS: usize = 3;

/// Maps streamed per channel when the source's moments are recomputed.
const ALL_MAPS: usize = 5;

/// Temp-ring depth: the vertical stage reads batches `s−3 ..= s−1` while the
/// horizontal stage writes batch `s`, and those four occupy distinct slots
/// modulo four.
const TEMP_SLOTS: usize = 4;

/// Out-ring depth: the vertical stage writes batch `s−2` while pooling reads
/// batch `s−3`, distinct slots modulo two.
const OUT_SLOTS: usize = 2;

/// One moment map's pipeline: its temp ring, its out ring, and one recursion
/// state per column strip.
#[derive(Debug, Default)]
struct MapPipeline {
    temp: [Vec<f32>; TEMP_SLOTS],
    out: [Vec<f32>; OUT_SLOTS],
    states: Vec<StripState>,
}

/// Reusable scratch for the streamed walk: one pipeline per (channel, map).
///
/// Everything here is `O(width)`; dropping it (the scorer's
/// `release_scratch`) costs nothing semantic.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    maps: Vec<MapPipeline>,
}

/// Read access to the live window of a temp ring, by absolute row index.
///
/// Rows outside the plane are the metric's zero padding; rows inside it are
/// served from whichever ring slot holds their batch. The caller only ever
/// asks for rows of the three live batches (the slot being written this
/// superstep is not in `slots`).
#[derive(Clone, Copy)]
struct RowSource<'a> {
    slots: [&'a [f32]; TEMP_SLOTS],
    zeros: &'a [f32],
    width: usize,
    height: isize,
}

impl RowSource<'_> {
    fn row(&self, i: isize) -> &[f32] {
        if i < 0 || i >= self.height {
            return self.zeros;
        }
        let Ok(i) = usize::try_from(i) else {
            return self.zeros;
        };
        let slot = self
            .slots
            .get((i / BAND_ROWS) % TEMP_SLOTS)
            .copied()
            .unwrap_or(&[]);
        let start = (i % BAND_ROWS) * self.width;
        slot.get(start..start + self.width).unwrap_or(self.zeros)
    }
}

/// One map's vertical-recursion state and ring handles for a single strip.
struct VertMap<'a> {
    rows: &'a RowSource<'a>,
    state: &'a mut StripState,
    out: &'a DisjointColumns,
}

/// One channel's vertical-recursion advance for one column strip across all
/// active moment maps (3 for `Moments`, 5 for `PlanesOnly`), fused into one
/// executor job to amortise Handoff dispatch and AVX2 entry.
struct VertChannelJob<'a> {
    maps: [Option<VertMap<'a>>; ALL_MAPS],
    x0: usize,
    cols: usize,
    batch: usize,
    batch_rows: usize,
    width: usize,
}

/// One channel's pooling of one completed batch into its running sums.
struct PoolJob<'a> {
    bands: MomentBands<'a>,
    total: &'a mut MapSums,
}

/// One executor item of one superstep.
enum Item<'a> {
    Horiz(BlurInput<'a>, &'a mut [f32], usize),
    HorizPair(&'a [f32], &'a mut [f32], &'a mut [f32], usize),
    VertChannel(VertChannelJob<'a>),
    Pool(PoolJob<'a>),
}

/// Per-map borrows carried from the splitting pass to item construction.
struct MapCtx<'a> {
    horiz_out: Option<&'a mut [f32]>,
    states: &'a mut Vec<StripState>,
}

/// One channel's completed-batch map slices for pooling.
#[derive(Default, Clone, Copy)]
struct PoolInputs<'a> {
    mu2: &'a [f32],
    s22: &'a [f32],
    s12: &'a [f32],
    ref_mu: Option<&'a [f32]>,
    ref_s11: Option<&'a [f32]>,
}

/// Pools every channel of one scale through the streamed pipeline.
///
/// `xyb` is the candidate's positive-XYB planes at this scale; the result is
/// bit-identical to blurring full mu/s22/s12 (and, for
/// [`ReferenceRetention::PlanesOnly`], the source's mu/s11) planes and
/// pooling them in fixed row bands.
pub(crate) fn channel_terms(
    scratch: &mut Scratch,
    reference: &ReferenceScale,
    retention: ReferenceRetention,
    xyb: &[Vec<f32>; 3],
    width: usize,
    height: usize,
    executor: &dyn BandExecutor,
) -> [ChannelTerms; 3] {
    let per_channel = match retention {
        ReferenceRetention::Moments => CANDIDATE_MAPS,
        ReferenceRetention::PlanesOnly => ALL_MAPS,
    };
    let strips = width.div_ceil(STRIP);
    scratch
        .maps
        .resize_with(3 * per_channel, MapPipeline::default);
    for pipeline in &mut scratch.maps {
        pipeline.states.resize_with(strips, || StripState::new(0));
        pipeline.states.truncate(strips);
        for (i, state) in pipeline.states.iter_mut().enumerate() {
            let x0 = i * STRIP;
            state.reset(width.saturating_sub(x0).min(STRIP));
        }
    }

    let batches = band_count(height);
    let band_len = width.saturating_mul(BAND_ROWS);
    let rows_in = |b: usize| height.saturating_sub(b * BAND_ROWS).min(BAND_ROWS);
    let mut totals = [MapSums::default(); 3];
    let zeros = vec![0.0f32; width];
    let height_i = isize::try_from(height).unwrap_or(isize::MAX);

    for s in 0..batches.saturating_add(3) {
        let hb = (s < batches).then_some(s);
        let vb = s.checked_sub(2).filter(|&b| b < batches);
        let pb = s.checked_sub(3).filter(|&b| b < batches);

        // Split every pipeline's rings for this superstep: the slot the
        // horizontal stage writes is exclusive, the slots the vertical stage
        // reads are shared, and the two out slots go one to the vertical
        // stage (exclusive, behind `DisjointColumns`) and one to pooling
        // (shared). The batch indices guarantee the parities never collide.
        let mut ctxs: Vec<MapCtx<'_>> = Vec::with_capacity(scratch.maps.len());
        let mut row_sources: Vec<Option<RowSource<'_>>> = Vec::with_capacity(scratch.maps.len());
        let mut disjoints: Vec<Option<DisjointColumns>> = Vec::with_capacity(scratch.maps.len());
        let mut pool_inputs = [PoolInputs::default(); 3];
        for (mi, pipeline) in scratch.maps.iter_mut().enumerate() {
            let channel = mi / per_channel;
            let kind = mi % per_channel;
            let MapPipeline { temp, out, states } = pipeline;

            let mut slot_refs: [&[f32]; TEMP_SLOTS] = [&[]; TEMP_SLOTS];
            let mut horiz_out: Option<&mut [f32]> = None;
            let [t0, t1, t2, t3] = temp;
            for (si, slot) in [t0, t1, t2, t3].into_iter().enumerate() {
                match hb {
                    Some(b) if b % TEMP_SLOTS == si => {
                        slot.resize(rows_in(b) * width, 0.0);
                        horiz_out = Some(slot.as_mut_slice());
                    }
                    _ => {
                        if let Some(shared) = slot_refs.get_mut(si) {
                            *shared = slot.as_slice();
                        }
                    }
                }
            }

            let [o0, o1] = out;
            let mut pool_slot: Option<&[f32]> = None;
            let mut vert_out: Option<DisjointColumns> = None;
            for (oi, slot) in [o0, o1].into_iter().enumerate() {
                if let Some(b) = vb.filter(|&b| b % OUT_SLOTS == oi) {
                    slot.resize(rows_in(b) * width, 0.0);
                    vert_out = Some(DisjointColumns::new(slot.as_mut_slice()));
                } else if pb.is_some_and(|b| b % OUT_SLOTS == oi) {
                    pool_slot = Some(slot.as_slice());
                }
            }
            disjoints.push(vert_out);

            if let (Some(slice), Some(inputs)) = (pool_slot, pool_inputs.get_mut(channel)) {
                match kind {
                    0 => inputs.mu2 = slice,
                    1 => inputs.s22 = slice,
                    2 => inputs.s12 = slice,
                    3 => inputs.ref_mu = Some(slice),
                    _ => inputs.ref_s11 = Some(slice),
                }
            }

            row_sources.push(vb.map(|_| RowSource {
                slots: slot_refs,
                zeros: zeros.as_slice(),
                width,
                height: height_i,
            }));
            ctxs.push(MapCtx { horiz_out, states });
        }

        let mut items: Vec<Item<'_>> = Vec::new();
        let mut ctx_iter = ctxs.into_iter();
        for channel in 0..3 {
            let mut ch_ctxs: [Option<MapCtx<'_>>; ALL_MAPS] = core::array::from_fn(|_| None);
            for slot in ch_ctxs.iter_mut().take(per_channel) {
                *slot = ctx_iter.next();
            }

            if let Some(b) = hb {
                let cand = xyb.get(channel).map_or(&[][..], Vec::as_slice);
                let refp = reference.xyb.get(channel).map_or(&[][..], Vec::as_slice);
                let cband = band_of(cand, b, band_len);
                let rband = band_of(refp, b, band_len);
                let [c0, c1, c2, c3, c4] = &mut ch_ctxs;
                let out_mu2 = c0.as_mut().and_then(|c| c.horiz_out.take());
                let out_s22 = c1.as_mut().and_then(|c| c.horiz_out.take());
                if let (Some(o0), Some(o1)) = (out_mu2, out_s22) {
                    items.push(Item::HorizPair(cband, o0, o1, width));
                }
                if let Some(o2) = c2.as_mut().and_then(|c| c.horiz_out.take()) {
                    items.push(Item::Horiz(BlurInput::Product(rband, cband), o2, width));
                }
                if per_channel == ALL_MAPS {
                    let out_rmu = c3.as_mut().and_then(|c| c.horiz_out.take());
                    let out_rs11 = c4.as_mut().and_then(|c| c.horiz_out.take());
                    if let (Some(o3), Some(o4)) = (out_rmu, out_rs11) {
                        items.push(Item::HorizPair(rband, o3, o4, width));
                    }
                }
            }

            if let Some(b) = vb {
                let batch_rows = rows_in(b);
                let base_mi = channel * per_channel;
                let mut state_iters: [Option<core::slice::IterMut<'_, StripState>>; ALL_MAPS] =
                    core::array::from_fn(|_| None);
                for (iter_slot, ctx) in state_iters.iter_mut().zip(ch_ctxs).take(per_channel) {
                    if let Some(ctx) = ctx {
                        *iter_slot = Some(ctx.states.iter_mut());
                    }
                }
                for t in 0..strips {
                    let x0 = t * STRIP;
                    let cols = width.saturating_sub(x0).min(STRIP);
                    let mut maps: [Option<VertMap<'_>>; ALL_MAPS] = core::array::from_fn(|_| None);
                    let mut any = false;
                    for (k, (iter_slot, map_slot)) in state_iters
                        .iter_mut()
                        .zip(maps.iter_mut())
                        .enumerate()
                        .take(per_channel)
                    {
                        let rows = row_sources.get(base_mi + k).and_then(Option::as_ref);
                        let state = iter_slot.as_mut().and_then(Iterator::next);
                        let out = disjoints.get(base_mi + k).and_then(Option::as_ref);
                        if let (Some(rows), Some(state), Some(out)) = (rows, state, out) {
                            *map_slot = Some(VertMap { rows, state, out });
                            any = true;
                        }
                    }
                    if any {
                        items.push(Item::VertChannel(VertChannelJob {
                            maps,
                            x0,
                            cols,
                            batch: b,
                            batch_rows,
                            width,
                        }));
                    }
                }
            }
        }
        if let Some(b) = pb {
            for ((channel, inputs), total) in pool_inputs.iter().enumerate().zip(totals.iter_mut())
            {
                let img1 = reference.xyb.get(channel).map_or(&[][..], Vec::as_slice);
                let img2 = xyb.get(channel).map_or(&[][..], Vec::as_slice);
                let (mu1, s11): (&[f32], &[f32]) = match retention {
                    ReferenceRetention::Moments => (
                        reference
                            .mu
                            .as_ref()
                            .and_then(|m| m.get(channel))
                            .map_or(&[][..], |p| band_of(p, b, band_len)),
                        reference
                            .s11
                            .as_ref()
                            .and_then(|m| m.get(channel))
                            .map_or(&[][..], |p| band_of(p, b, band_len)),
                    ),
                    ReferenceRetention::PlanesOnly => {
                        (inputs.ref_mu.unwrap_or(&[]), inputs.ref_s11.unwrap_or(&[]))
                    }
                };
                items.push(Item::Pool(PoolJob {
                    bands: MomentBands {
                        img1: band_of(img1, b, band_len),
                        mu1,
                        s11,
                        img2: band_of(img2, b, band_len),
                        mu2: inputs.mu2,
                        s22: inputs.s22,
                        s12: inputs.s12,
                    },
                    total,
                }));
            }
        }

        let handoff = Handoff::new(items);
        executor.run(handoff.len(), &|index| match handoff.take(index) {
            Some(Item::Horiz(input, out_band, w)) => horizontal_band(input, out_band, w),
            Some(Item::HorizPair(in_band, out_p, out_s, w)) => {
                horizontal_band_plane_and_square(in_band, out_p, out_s, w);
            }
            Some(Item::VertChannel(job)) => vert_channel_batch(job),
            Some(Item::Pool(job)) => {
                let mut partial = MapSums::default();
                accumulate_band(&job.bands, &mut partial);
                job.total.add(&partial);
            }
            None => {}
        });
    }

    let pixels = width * height;
    let mut channels = [ChannelTerms::default(); 3];
    for (out, total) in channels.iter_mut().zip(&totals) {
        *out = ChannelTerms::from_sums(total, pixels);
    }
    channels
}

/// Candidate/reference batch-ring depth for `StreamedScale0Scorer`:
/// 5 slots keep `Prep(b)` (writing `b % 5`) strictly disjoint from
/// `Horiz(b - 1)` (reading `(b - 1) % 5`) and `Pool(b - 4)` (reading
/// `(b - 4) % 5`), allowing `Prep(b)` and `Superstep(b - 1)` to execute inside
/// a SINGLE `executor.run` barrier per batch (halving thread barriers
/// bit-identically).
#[cfg(feature = "evaluator")]
const RING_SLOTS: usize = 5;

/// Push-driven streamed scorer for scale 0: consumes `BAND_ROWS`-row (32-row)
/// positive-XYB batches one at a time using a 5-slot batch ring (~12 MiB at
/// 3384px width) instead of retaining full-resolution `f32` planes (~371 MiB).
///
/// Bit-identical to [`channel_terms`] by construction: every superstep executes
/// the exact same horizontal blur, vertical recursion, and pooling order, while
/// pipelining batch `b`'s prep inside superstep `b - 1`'s worker fan-out.
#[cfg(feature = "evaluator")]
pub(crate) struct StreamedScale0Scorer {
    width: usize,
    height: usize,
    batches: usize,
    retention: ReferenceRetention,
    per_channel: usize,
    totals: [MapSums; 3],
    zeros: Vec<f32>,
    ref_ring: [[Vec<f32>; 3]; RING_SLOTS],
    cand_ring: [[Vec<f32>; 3]; RING_SLOTS],
    next_batch: usize,
}

#[cfg(feature = "evaluator")]
enum PrepJob<'a> {
    CandXyb {
        cand_linear: [&'a [f32]; 3],
        lo: usize,
        rp: &'a mut [f32],
        gp: &'a mut [f32],
        bp: &'a mut [f32],
    },
    CandSrgb8Xyb {
        rgb: &'a [u8],
        lut: &'a [f32; 256],
        lo_px: usize,
        rp: &'a mut [f32],
        gp: &'a mut [f32],
        bp: &'a mut [f32],
    },
    RefXyb {
        compact: &'a crate::reference::CompactScale0,
        px_off: usize,
        rp: &'a mut [f32],
        gp: &'a mut [f32],
        bp: &'a mut [f32],
    },
    DownscaleLinear {
        src: &'a [f32],
        width: usize,
        rows: usize,
        dst: &'a mut [f32],
    },
    DownscaleSrgb8 {
        rgb: &'a [u8],
        lut: &'a [f32; 256],
        width: usize,
        rows: usize,
        dst_r: &'a mut [f32],
        dst_g: &'a mut [f32],
        dst_b: &'a mut [f32],
    },
}

#[cfg(feature = "evaluator")]
#[allow(
    clippy::indexing_slicing,
    reason = "u8 index into [f32; 256] LUT is statically in bounds"
)]
fn run_prep_job(job: PrepJob<'_>) {
    match job {
        PrepJob::CandXyb {
            cand_linear,
            lo,
            rp,
            gp,
            bp,
        } => {
            let hi = lo.saturating_add(rp.len());
            crate::color::planes_to_positive_xyb(
                cand_linear[0].get(lo..hi).unwrap_or(&[]),
                cand_linear[1].get(lo..hi).unwrap_or(&[]),
                cand_linear[2].get(lo..hi).unwrap_or(&[]),
                rp,
                gp,
                bp,
            );
        }
        PrepJob::CandSrgb8Xyb {
            rgb,
            lut,
            lo_px,
            rp,
            gp,
            bp,
        } => {
            let s0 = lo_px.saturating_mul(3);
            let s1 = s0.saturating_add(rp.len().saturating_mul(3)).min(rgb.len());
            if let Some(src) = rgb.get(s0..s1) {
                let n = (src.len() / 3).min(rp.len()).min(gp.len()).min(bp.len());
                let quads = n / 4;
                for q in 0..quads {
                    let si = q * 12;
                    let di = q * 4;
                    rp[di] = lut[usize::from(src[si])];
                    gp[di] = lut[usize::from(src[si + 1])];
                    bp[di] = lut[usize::from(src[si + 2])];
                    rp[di + 1] = lut[usize::from(src[si + 3])];
                    gp[di + 1] = lut[usize::from(src[si + 4])];
                    bp[di + 1] = lut[usize::from(src[si + 5])];
                    rp[di + 2] = lut[usize::from(src[si + 6])];
                    gp[di + 2] = lut[usize::from(src[si + 7])];
                    bp[di + 2] = lut[usize::from(src[si + 8])];
                    rp[di + 3] = lut[usize::from(src[si + 9])];
                    gp[di + 3] = lut[usize::from(src[si + 10])];
                    bp[di + 3] = lut[usize::from(src[si + 11])];
                }
                for i in (quads * 4)..n {
                    let si = i * 3;
                    rp[i] = lut[usize::from(src[si])];
                    gp[i] = lut[usize::from(src[si + 1])];
                    bp[i] = lut[usize::from(src[si + 2])];
                }
            }
            crate::color::planes_to_positive_xyb_in_place(rp, gp, bp);
        }
        PrepJob::RefXyb {
            compact,
            px_off,
            rp,
            gp,
            bp,
        } => {
            compact.fill_positive_xyb_subslice(px_off, rp, gp, bp);
        }
        PrepJob::DownscaleLinear {
            src,
            width,
            rows,
            dst,
        } => {
            crate::pyramid::downscale_by_2(src, width, rows, dst);
        }
        PrepJob::DownscaleSrgb8 {
            rgb,
            lut,
            width,
            rows,
            dst_r,
            dst_g,
            dst_b,
        } => {
            if width == 0 || rows == 0 {
                return;
            }
            let out_w = crate::pyramid::half(width);
            let out_h = crate::pyramid::half(rows);
            let last_x = width - 1;
            let last_y = rows - 1;
            let row_bytes = width.saturating_mul(3);
            let full_pairs = width / 2;
            for oy in 0..out_h {
                let y0 = (oy * 2).min(last_y);
                let y1 = (oy * 2 + 1).min(last_y);
                let r0_base = y0.saturating_mul(row_bytes);
                let r1_base = y1.saturating_mul(row_bytes);
                let out_base = oy.saturating_mul(out_w);
                if let (Some(src0), Some(src1), Some(ro), Some(go), Some(bo)) = (
                    rgb.get(r0_base..r0_base.saturating_add(full_pairs.saturating_mul(6))),
                    rgb.get(r1_base..r1_base.saturating_add(full_pairs.saturating_mul(6))),
                    dst_r.get_mut(out_base..out_base.saturating_add(full_pairs)),
                    dst_g.get_mut(out_base..out_base.saturating_add(full_pairs)),
                    dst_b.get_mut(out_base..out_base.saturating_add(full_pairs)),
                ) {
                    for ((((p0, p1), r_slot), g_slot), b_slot) in src0
                        .chunks_exact(6)
                        .zip(src1.chunks_exact(6))
                        .zip(ro.iter_mut())
                        .zip(go.iter_mut())
                        .zip(bo.iter_mut())
                    {
                        if let (&[r00, g00, b00, r01, g01, b01], &[r10, g10, b10, r11, g11, b11]) =
                            (p0, p1)
                        {
                            *r_slot = (lut[usize::from(r00)]
                                + lut[usize::from(r01)]
                                + lut[usize::from(r10)]
                                + lut[usize::from(r11)])
                                * 0.25;
                            *g_slot = (lut[usize::from(g00)]
                                + lut[usize::from(g01)]
                                + lut[usize::from(g10)]
                                + lut[usize::from(g11)])
                                * 0.25;
                            *b_slot = (lut[usize::from(b00)]
                                + lut[usize::from(b01)]
                                + lut[usize::from(b10)]
                                + lut[usize::from(b11)])
                                * 0.25;
                        }
                    }
                }
                if full_pairs < out_w {
                    let x0 = last_x.saturating_mul(3);
                    let i00 = r0_base + x0;
                    let i10 = r1_base + x0;
                    let out_idx = out_base + full_pairs;
                    let sample = |base: usize, ch: usize| -> f32 {
                        rgb.get(base + ch).map_or(0.0, |&v| lut[usize::from(v)])
                    };
                    if let Some(slot) = dst_r.get_mut(out_idx) {
                        let s0 = sample(i00, 0);
                        let s1 = sample(i10, 0);
                        *slot = (s0 + s0 + s1 + s1) * 0.25;
                    }
                    if let Some(slot) = dst_g.get_mut(out_idx) {
                        let s0 = sample(i00, 1);
                        let s1 = sample(i10, 1);
                        *slot = (s0 + s0 + s1 + s1) * 0.25;
                    }
                    if let Some(slot) = dst_b.get_mut(out_idx) {
                        let s0 = sample(i00, 2);
                        let s1 = sample(i10, 2);
                        *slot = (s0 + s0 + s1 + s1) * 0.25;
                    }
                }
            }
        }
    }
}

#[cfg(feature = "evaluator")]
type RingReadSlots<'a> = [[&'a [f32]; 3]; RING_SLOTS];

/// Splits a 5-slot ring into an exclusive mutable handle for `write_idx` and
/// shared slice views for all remaining slots without `unsafe`.
#[cfg(feature = "evaluator")]
fn split_ring_slot(
    ring: &mut [[Vec<f32>; 3]; RING_SLOTS],
    write_idx: Option<usize>,
) -> (Option<&mut [Vec<f32>; 3]>, RingReadSlots<'_>) {
    let mut write_slot = None;
    let mut read_slots: RingReadSlots<'_> = [[&[]; 3]; RING_SLOTS];
    for (idx, slot) in ring.iter_mut().enumerate() {
        if write_idx == Some(idx) {
            write_slot = Some(slot);
        } else if let Some(dst) = read_slots.get_mut(idx) {
            *dst = [slot[0].as_slice(), slot[1].as_slice(), slot[2].as_slice()];
        }
    }
    (write_slot, read_slots)
}

#[cfg(feature = "evaluator")]
impl StreamedScale0Scorer {
    pub(crate) fn new(
        scratch: &mut Scratch,
        width: usize,
        height: usize,
        retention: ReferenceRetention,
    ) -> Self {
        let per_channel = match retention {
            ReferenceRetention::Moments => CANDIDATE_MAPS,
            ReferenceRetention::PlanesOnly => ALL_MAPS,
        };
        let strips = width.div_ceil(STRIP);
        scratch
            .maps
            .resize_with(3 * per_channel, MapPipeline::default);
        for pipeline in &mut scratch.maps {
            pipeline.states.resize_with(strips, || StripState::new(0));
            pipeline.states.truncate(strips);
            for (i, state) in pipeline.states.iter_mut().enumerate() {
                let x0 = i * STRIP;
                state.reset(width.saturating_sub(x0).min(STRIP));
            }
        }
        Self {
            width,
            height,
            batches: band_count(height),
            retention,
            per_channel,
            totals: [MapSums::default(); 3],
            zeros: vec![0.0f32; width],
            ref_ring: core::array::from_fn(|_| [Vec::new(), Vec::new(), Vec::new()]),
            cand_ring: core::array::from_fn(|_| [Vec::new(), Vec::new(), Vec::new()]),
            next_batch: 0,
        }
    }

    /// Consumes the next 32-row linear-RGB candidate batch, fusing batch `b`'s
    /// candidate XYB, reference XYB, and scale-1 downscale into the SAME
    /// `executor.run` barrier as superstep `b - 1` (cutting Scale-0 barriers
    /// in half bit-identically).
    pub(crate) fn push_linear_batch_with_scale1(
        &mut self,
        scratch: &mut Scratch,
        reference: &ReferenceScale,
        compact: Option<&crate::reference::CompactScale0>,
        cand_linear: [&[f32]; 3],
        scale1_out: Option<[&mut [f32]; 3]>,
        executor: &dyn BandExecutor,
    ) {
        let b = self.next_batch;
        if b >= self.batches {
            return;
        }
        let rows = self
            .height
            .saturating_sub(b.saturating_mul(BAND_ROWS))
            .min(BAND_ROWS);
        let pixels = self.width.saturating_mul(rows);
        let slot = b % RING_SLOTS;

        let (cand_write, cand_reads) = split_ring_slot(&mut self.cand_ring, Some(slot));
        let (ref_write, ref_reads) =
            split_ring_slot(&mut self.ref_ring, compact.is_some().then_some(slot));
        let mut prep: Vec<PrepJob<'_>> = Vec::with_capacity(11);
        if pixels > 0 {
            let sub_rows = rows.div_ceil(4).max(1);
            let sub_len = self.width.saturating_mul(sub_rows);

            if let Some(cand_slot) = cand_write {
                for plane in cand_slot.iter_mut() {
                    crate::bands::shaped_in_place(plane, pixels);
                }
                let [cx, cy, cb] = cand_slot;
                for (idx, ((rp, gp), bp)) in cx
                    .chunks_mut(sub_len)
                    .zip(cy.chunks_mut(sub_len))
                    .zip(cb.chunks_mut(sub_len))
                    .enumerate()
                {
                    prep.push(PrepJob::CandXyb {
                        cand_linear,
                        lo: idx.saturating_mul(sub_len),
                        rp,
                        gp,
                        bp,
                    });
                }
            }

            if let (Some(c), Some(ref_slot)) = (compact, ref_write) {
                for plane in ref_slot.iter_mut() {
                    crate::bands::shaped_in_place(plane, pixels);
                }
                let start_px = b.saturating_mul(BAND_ROWS).saturating_mul(self.width);
                let [rx, ry, rb] = ref_slot;
                for (idx, ((rp, gp), bp)) in rx
                    .chunks_mut(sub_len)
                    .zip(ry.chunks_mut(sub_len))
                    .zip(rb.chunks_mut(sub_len))
                    .enumerate()
                {
                    prep.push(PrepJob::RefXyb {
                        compact: c,
                        px_off: start_px.saturating_add(idx.saturating_mul(sub_len)),
                        rp,
                        gp,
                        bp,
                    });
                }
            }

            if let Some([d0, d1, d2]) = scale1_out {
                prep.push(PrepJob::DownscaleLinear {
                    src: cand_linear[0],
                    width: self.width,
                    rows,
                    dst: d0,
                });
                prep.push(PrepJob::DownscaleLinear {
                    src: cand_linear[1],
                    width: self.width,
                    rows,
                    dst: d1,
                });
                prep.push(PrepJob::DownscaleLinear {
                    src: cand_linear[2],
                    width: self.width,
                    rows,
                    dst: d2,
                });
            }
        }

        let superstep = b.checked_sub(1);
        run_fused_step(
            self.width,
            self.height,
            self.batches,
            self.retention,
            self.per_channel,
            &mut self.totals,
            &self.zeros,
            scratch,
            reference,
            compact.is_some(),
            &cand_reads,
            &ref_reads,
            superstep,
            prep,
            executor,
        );
        self.next_batch = b.saturating_add(1);
    }

    /// Consumes the next 32-row interleaved 8-bit sRGB candidate batch,
    /// parallelizing candidate LUT deinterleave + XYB + scale-1 downscale
    /// inside the same fused barrier as superstep `b - 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_srgb8_batch_with_scale1(
        &mut self,
        scratch: &mut Scratch,
        reference: &ReferenceScale,
        compact: Option<&crate::reference::CompactScale0>,
        cand_rgb: &[u8],
        lut: &[f32; 256],
        scale1_out: Option<[&mut [f32]; 3]>,
        executor: &dyn BandExecutor,
    ) {
        let b = self.next_batch;
        if b >= self.batches {
            return;
        }
        let rows = self
            .height
            .saturating_sub(b.saturating_mul(BAND_ROWS))
            .min(BAND_ROWS);
        let pixels = self.width.saturating_mul(rows);
        let slot = b % RING_SLOTS;

        let (cand_write, cand_reads) = split_ring_slot(&mut self.cand_ring, Some(slot));
        let (ref_write, ref_reads) =
            split_ring_slot(&mut self.ref_ring, compact.is_some().then_some(slot));
        let mut prep: Vec<PrepJob<'_>> = Vec::with_capacity(10);
        if pixels > 0 {
            let sub_rows = rows.div_ceil(4).max(1);
            let sub_len = self.width.saturating_mul(sub_rows);

            if let Some(cand_slot) = cand_write {
                for plane in cand_slot.iter_mut() {
                    crate::bands::shaped_in_place(plane, pixels);
                }
                let [cx, cy, cb] = cand_slot;
                for (idx, ((rp, gp), bp)) in cx
                    .chunks_mut(sub_len)
                    .zip(cy.chunks_mut(sub_len))
                    .zip(cb.chunks_mut(sub_len))
                    .enumerate()
                {
                    prep.push(PrepJob::CandSrgb8Xyb {
                        rgb: cand_rgb,
                        lut,
                        lo_px: idx.saturating_mul(sub_len),
                        rp,
                        gp,
                        bp,
                    });
                }
            }

            if let (Some(c), Some(ref_slot)) = (compact, ref_write) {
                for plane in ref_slot.iter_mut() {
                    crate::bands::shaped_in_place(plane, pixels);
                }
                let start_px = b.saturating_mul(BAND_ROWS).saturating_mul(self.width);
                let [rx, ry, rb] = ref_slot;
                for (idx, ((rp, gp), bp)) in rx
                    .chunks_mut(sub_len)
                    .zip(ry.chunks_mut(sub_len))
                    .zip(rb.chunks_mut(sub_len))
                    .enumerate()
                {
                    prep.push(PrepJob::RefXyb {
                        compact: c,
                        px_off: start_px.saturating_add(idx.saturating_mul(sub_len)),
                        rp,
                        gp,
                        bp,
                    });
                }
            }

            if let Some([d0, d1, d2]) = scale1_out {
                prep.push(PrepJob::DownscaleSrgb8 {
                    rgb: cand_rgb,
                    lut,
                    width: self.width,
                    rows,
                    dst_r: d0,
                    dst_g: d1,
                    dst_b: d2,
                });
            }
        }

        let superstep = b.checked_sub(1);
        run_fused_step(
            self.width,
            self.height,
            self.batches,
            self.retention,
            self.per_channel,
            &mut self.totals,
            &self.zeros,
            scratch,
            reference,
            compact.is_some(),
            &cand_reads,
            &ref_reads,
            superstep,
            prep,
            executor,
        );
        self.next_batch = b.saturating_add(1);
    }

    /// Consumes the next 32-row already-converted positive-XYB candidate batch.
    pub(crate) fn push_xyb_batch(
        &mut self,
        scratch: &mut Scratch,
        reference: &ReferenceScale,
        compact: Option<&crate::reference::CompactScale0>,
        cand_xyb: [&[f32]; 3],
        executor: &dyn BandExecutor,
    ) {
        let b = self.next_batch;
        if b >= self.batches {
            return;
        }
        let rows = self
            .height
            .saturating_sub(b.saturating_mul(BAND_ROWS))
            .min(BAND_ROWS);
        let pixels = self.width.saturating_mul(rows);
        let slot = b % RING_SLOTS;
        if let Some(cand_slot) = self.cand_ring.get_mut(slot) {
            for (dst, src) in cand_slot.iter_mut().zip(cand_xyb) {
                crate::bands::shaped_in_place(dst, pixels);
                if let Some(s) = src.get(..pixels) {
                    dst.copy_from_slice(s);
                }
            }
        }
        let (_, cand_reads) = split_ring_slot(&mut self.cand_ring, None);
        let (ref_write, ref_reads) =
            split_ring_slot(&mut self.ref_ring, compact.is_some().then_some(slot));
        let mut prep: Vec<PrepJob<'_>> = Vec::with_capacity(4);
        if pixels > 0
            && let (Some(c), Some(ref_slot)) = (compact, ref_write)
        {
            for plane in ref_slot.iter_mut() {
                crate::bands::shaped_in_place(plane, pixels);
            }
            let sub_rows = rows.div_ceil(4).max(1);
            let sub_len = self.width.saturating_mul(sub_rows);
            let start_px = b.saturating_mul(BAND_ROWS).saturating_mul(self.width);
            let [rx, ry, rb] = ref_slot;
            for (idx, ((rp, gp), bp)) in rx
                .chunks_mut(sub_len)
                .zip(ry.chunks_mut(sub_len))
                .zip(rb.chunks_mut(sub_len))
                .enumerate()
            {
                prep.push(PrepJob::RefXyb {
                    compact: c,
                    px_off: start_px.saturating_add(idx.saturating_mul(sub_len)),
                    rp,
                    gp,
                    bp,
                });
            }
        }
        let superstep = b.checked_sub(1);
        run_fused_step(
            self.width,
            self.height,
            self.batches,
            self.retention,
            self.per_channel,
            &mut self.totals,
            &self.zeros,
            scratch,
            reference,
            compact.is_some(),
            &cand_reads,
            &ref_reads,
            superstep,
            prep,
            executor,
        );
        self.next_batch = b.saturating_add(1);
    }

    /// Flushes the remaining 4 supersteps (`batches - 1 .. batches + 3`) and
    /// returns the normalized terms.
    /// Certified partial Scale-0 [`ChannelTerms`] dividing accumulated
    /// non-negative [`MapSums`] by the **fixed full-frame** `width * height`
    /// (never `rows_seen * width`). Because every SSIMULACRA2 weight is
    /// non-negative and `MapSums` is monotonically non-decreasing, the
    /// resulting Scale-0 weighted error is a mathematical lower bound on the
    /// final full-pyramid error and `remap(...)` is a certified upper bound on
    /// the final canonical score.
    pub(crate) fn partial_channel_terms(&self) -> [ChannelTerms; 3] {
        let pixels = self.width.saturating_mul(self.height);
        let mut channels = [ChannelTerms::default(); 3];
        for (out, total) in channels.iter_mut().zip(&self.totals) {
            *out = ChannelTerms::from_sums(total, pixels);
        }
        channels
    }

    pub(crate) fn finish(
        mut self,
        scratch: &mut Scratch,
        reference: &ReferenceScale,
        has_compact_ref: bool,
        executor: &dyn BandExecutor,
    ) -> [ChannelTerms; 3] {
        if self.next_batch > 0 {
            let start_s = self.next_batch.saturating_sub(1);
            let end_s = self.batches.saturating_add(3);
            let (_, cand_reads) = split_ring_slot(&mut self.cand_ring, None);
            let (_, ref_reads) = split_ring_slot(&mut self.ref_ring, None);
            for s in start_s..end_s {
                run_fused_step(
                    self.width,
                    self.height,
                    self.batches,
                    self.retention,
                    self.per_channel,
                    &mut self.totals,
                    &self.zeros,
                    scratch,
                    reference,
                    has_compact_ref,
                    &cand_reads,
                    &ref_reads,
                    Some(s),
                    Vec::new(),
                    executor,
                );
            }
        }
        let pixels = self.width.saturating_mul(self.height);
        let mut channels = [ChannelTerms::default(); 3];
        for (out, total) in channels.iter_mut().zip(&self.totals) {
            *out = ChannelTerms::from_sums(total, pixels);
        }
        channels
    }
}

#[cfg(feature = "evaluator")]
#[allow(clippy::too_many_arguments)]
fn run_fused_step<'a>(
    width: usize,
    height: usize,
    batches: usize,
    retention: ReferenceRetention,
    per_channel: usize,
    totals: &mut [MapSums; 3],
    zeros: &[f32],
    scratch: &mut Scratch,
    reference: &ReferenceScale,
    has_compact_ref: bool,
    cand_reads: &[[&[f32]; 3]; RING_SLOTS],
    ref_reads: &[[&[f32]; 3]; RING_SLOTS],
    superstep: Option<usize>,
    prep: Vec<PrepJob<'a>>,
    executor: &dyn BandExecutor,
) {
    enum FusedItem<'b> {
        Prep(PrepJob<'b>),
        Super(Item<'b>),
    }

    let Some(s) = superstep else {
        if !prep.is_empty() {
            let handoff = Handoff::new(prep);
            executor.run(handoff.len(), &|index| {
                if let Some(job) = handoff.take(index) {
                    run_prep_job(job);
                }
            });
        }
        return;
    };

    let strips = width.div_ceil(STRIP);
    let band_len = width.saturating_mul(BAND_ROWS);
    let rows_in = |b: usize| height.saturating_sub(b * BAND_ROWS).min(BAND_ROWS);
    let height_i = isize::try_from(height).unwrap_or(isize::MAX);

    let hb = (s < batches).then_some(s);
    let vb = s.checked_sub(2).filter(|&b| b < batches);
    let pb = s.checked_sub(3).filter(|&b| b < batches);

    let mut ctxs: Vec<MapCtx<'_>> = Vec::with_capacity(scratch.maps.len());
    let mut row_sources: Vec<Option<RowSource<'_>>> = Vec::with_capacity(scratch.maps.len());
    let mut disjoints: Vec<Option<DisjointColumns>> = Vec::with_capacity(scratch.maps.len());
    let mut pool_inputs = [PoolInputs::default(); 3];
    for (mi, pipeline) in scratch.maps.iter_mut().enumerate() {
        let channel = mi / per_channel;
        let kind = mi % per_channel;
        let MapPipeline { temp, out, states } = pipeline;

        let mut slot_refs: [&[f32]; TEMP_SLOTS] = [&[]; TEMP_SLOTS];
        let mut horiz_out: Option<&mut [f32]> = None;
        let [t0, t1, t2, t3] = temp;
        for (si, slot) in [t0, t1, t2, t3].into_iter().enumerate() {
            match hb {
                Some(b) if b % TEMP_SLOTS == si => {
                    slot.resize(rows_in(b) * width, 0.0);
                    horiz_out = Some(slot.as_mut_slice());
                }
                _ => {
                    if let Some(shared) = slot_refs.get_mut(si) {
                        *shared = slot.as_slice();
                    }
                }
            }
        }

        let [o0, o1] = out;
        let mut pool_slot: Option<&[f32]> = None;
        let mut vert_out: Option<DisjointColumns> = None;
        for (oi, slot) in [o0, o1].into_iter().enumerate() {
            if let Some(b) = vb.filter(|&b| b % OUT_SLOTS == oi) {
                slot.resize(rows_in(b) * width, 0.0);
                vert_out = Some(DisjointColumns::new(slot.as_mut_slice()));
            } else if pb.is_some_and(|b| b % OUT_SLOTS == oi) {
                pool_slot = Some(slot.as_slice());
            }
        }
        disjoints.push(vert_out);

        if let (Some(slice), Some(inputs)) = (pool_slot, pool_inputs.get_mut(channel)) {
            match kind {
                0 => inputs.mu2 = slice,
                1 => inputs.s22 = slice,
                2 => inputs.s12 = slice,
                3 => inputs.ref_mu = Some(slice),
                _ => inputs.ref_s11 = Some(slice),
            }
        }

        row_sources.push(vb.map(|_| RowSource {
            slots: slot_refs,
            zeros,
            width,
            height: height_i,
        }));
        ctxs.push(MapCtx { horiz_out, states });
    }

    let mut items: Vec<FusedItem<'_>> = Vec::with_capacity(prep.len() + 32);
    for job in prep {
        items.push(FusedItem::Prep(job));
    }

    let mut ctx_iter = ctxs.into_iter();
    for channel in 0..3 {
        let mut ch_ctxs: [Option<MapCtx<'_>>; ALL_MAPS] = core::array::from_fn(|_| None);
        for slot in ch_ctxs.iter_mut().take(per_channel) {
            *slot = ctx_iter.next();
        }

        if let Some(b) = hb {
            let cband = cand_reads
                .get(b % RING_SLOTS)
                .and_then(|arr| arr.get(channel))
                .copied()
                .unwrap_or(&[]);
            let rband = if has_compact_ref {
                ref_reads
                    .get(b % RING_SLOTS)
                    .and_then(|arr| arr.get(channel))
                    .copied()
                    .unwrap_or(&[])
            } else {
                let refp = reference.xyb.get(channel).map_or(&[][..], Vec::as_slice);
                band_of(refp, b, band_len)
            };
            let [c0, c1, c2, c3, c4] = &mut ch_ctxs;
            let out_mu2 = c0.as_mut().and_then(|c| c.horiz_out.take());
            let out_s22 = c1.as_mut().and_then(|c| c.horiz_out.take());
            if let (Some(o0), Some(o1)) = (out_mu2, out_s22) {
                items.push(FusedItem::Super(Item::HorizPair(cband, o0, o1, width)));
            }
            if let Some(o2) = c2.as_mut().and_then(|c| c.horiz_out.take()) {
                items.push(FusedItem::Super(Item::Horiz(
                    BlurInput::Product(rband, cband),
                    o2,
                    width,
                )));
            }
            if per_channel == ALL_MAPS {
                let out_rmu = c3.as_mut().and_then(|c| c.horiz_out.take());
                let out_rs11 = c4.as_mut().and_then(|c| c.horiz_out.take());
                if let (Some(o3), Some(o4)) = (out_rmu, out_rs11) {
                    items.push(FusedItem::Super(Item::HorizPair(rband, o3, o4, width)));
                }
            }
        }

        if let Some(b) = vb {
            let batch_rows = rows_in(b);
            let base_mi = channel * per_channel;
            let mut state_iters: [Option<core::slice::IterMut<'_, StripState>>; ALL_MAPS] =
                core::array::from_fn(|_| None);
            for (iter_slot, ctx) in state_iters.iter_mut().zip(ch_ctxs).take(per_channel) {
                if let Some(ctx) = ctx {
                    *iter_slot = Some(ctx.states.iter_mut());
                }
            }
            for t in 0..strips {
                let x0 = t * STRIP;
                let cols = width.saturating_sub(x0).min(STRIP);
                let mut maps: [Option<VertMap<'_>>; ALL_MAPS] = core::array::from_fn(|_| None);
                let mut any = false;
                for (k, (iter_slot, map_slot)) in state_iters
                    .iter_mut()
                    .zip(maps.iter_mut())
                    .enumerate()
                    .take(per_channel)
                {
                    let rows = row_sources.get(base_mi + k).and_then(Option::as_ref);
                    let state = iter_slot.as_mut().and_then(Iterator::next);
                    let out = disjoints.get(base_mi + k).and_then(Option::as_ref);
                    if let (Some(rows), Some(state), Some(out)) = (rows, state, out) {
                        *map_slot = Some(VertMap { rows, state, out });
                        any = true;
                    }
                }
                if any {
                    items.push(FusedItem::Super(Item::VertChannel(VertChannelJob {
                        maps,
                        x0,
                        cols,
                        batch: b,
                        batch_rows,
                        width,
                    })));
                }
            }
        }
    }
    if let Some(b) = pb {
        for ((channel, inputs), total) in pool_inputs.iter().enumerate().zip(totals.iter_mut()) {
            let img1 = if has_compact_ref {
                ref_reads
                    .get(b % RING_SLOTS)
                    .and_then(|arr| arr.get(channel))
                    .copied()
                    .unwrap_or(&[])
            } else {
                let refp = reference.xyb.get(channel).map_or(&[][..], Vec::as_slice);
                band_of(refp, b, band_len)
            };
            let img2 = cand_reads
                .get(b % RING_SLOTS)
                .and_then(|arr| arr.get(channel))
                .copied()
                .unwrap_or(&[]);
            let (mu1, s11): (&[f32], &[f32]) = match retention {
                ReferenceRetention::Moments => (
                    reference
                        .mu
                        .as_ref()
                        .and_then(|m| m.get(channel))
                        .map_or(&[][..], |p| band_of(p, b, band_len)),
                    reference
                        .s11
                        .as_ref()
                        .and_then(|m| m.get(channel))
                        .map_or(&[][..], |p| band_of(p, b, band_len)),
                ),
                ReferenceRetention::PlanesOnly => {
                    (inputs.ref_mu.unwrap_or(&[]), inputs.ref_s11.unwrap_or(&[]))
                }
            };
            items.push(FusedItem::Super(Item::Pool(PoolJob {
                bands: MomentBands {
                    img1,
                    mu1,
                    s11,
                    img2,
                    mu2: inputs.mu2,
                    s22: inputs.s22,
                    s12: inputs.s12,
                },
                total,
            })));
        }
    }

    let handoff = Handoff::new(items);
    executor.run(handoff.len(), &|index| match handoff.take(index) {
        Some(FusedItem::Prep(job)) => run_prep_job(job),
        Some(FusedItem::Super(Item::Horiz(input, out_band, w))) => {
            horizontal_band(input, out_band, w);
        }
        Some(FusedItem::Super(Item::HorizPair(in_band, out_p, out_s, w))) => {
            horizontal_band_plane_and_square(in_band, out_p, out_s, w);
        }
        Some(FusedItem::Super(Item::VertChannel(job))) => vert_channel_batch(job),
        Some(FusedItem::Super(Item::Pool(job))) => {
            let mut partial = MapSums::default();
            accumulate_band(&job.bands, &mut partial);
            job.total.add(&partial);
        }
        None => {}
    });
}

/// One channel's vertical advance for one column strip across all active maps.
/// Dispatched to an AVX2 build where the host supports it.
fn vert_channel_batch(job: VertChannelJob<'_>) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2() {
        // SAFETY: `vert_channel_batch_avx2` only requires that the host support
        // AVX2+FMA, which `has_avx2` has just confirmed.
        #[allow(unsafe_code)]
        unsafe {
            vert_channel_batch_avx2(job);
        }
        return;
    }
    vert_channel_batch_impl(job);
}

/// [`vert_channel_batch`] compiled for AVX2.
///
/// Calling it is `unsafe` unless the host supports AVX2 (see
/// [`crate::cpu::has_avx2`]); that is the whole contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    reason = "AVX2 batch vertical blur on disjoint column windows"
)]
fn vert_channel_batch_avx2(job: VertChannelJob<'_>) {
    let VertChannelJob {
        maps,
        x0,
        cols,
        batch,
        batch_rows,
        width,
    } = job;
    let base = isize::try_from(batch * BAND_ROWS).unwrap_or(isize::MAX);
    let start = if batch == 0 { 1 - RADIUS } else { base };
    let end = base.saturating_add(isize::try_from(batch_rows).unwrap_or(0));
    let mut tops: [&[f32]; BAND_ROWS + 8] = [&[]; BAND_ROWS + 8];
    let mut bots: [&[f32]; BAND_ROWS + 8] = [&[]; BAND_ROWS + 8];
    let mut outs: [Option<&mut [f32]>; BAND_ROWS + 8] = core::array::from_fn(|_| None);
    for map in maps.into_iter().flatten() {
        let VertMap { rows, state, out } = map;
        let mut count = 0usize;
        let mut n = start;
        while n < end && count < tops.len() {
            if let Some(slot) = tops.get_mut(count) {
                *slot = rows.row(n - RADIUS - 1).get(x0..x0 + cols).unwrap_or(&[]);
            }
            if let Some(slot) = bots.get_mut(count) {
                *slot = rows.row(n + RADIUS - 1).get(x0..x0 + cols).unwrap_or(&[]);
            }
            if let Some(slot) = outs.get_mut(count) {
                *slot = usize::try_from(n - base).ok().and_then(|local| {
                    // SAFETY: this strip's `x0 .. x0 + cols` columns are disjoint
                    // across workers and `local < batch_rows`.
                    unsafe { out.window(local * width + x0, cols) }
                });
            }
            count += 1;
            n += 1;
        }
        // SAFETY: AVX2 is enabled by `#[target_feature]` and all slices are valid.
        unsafe {
            crate::blur::vertical_batch_avx2(
                tops.get(..count).unwrap_or(&[]),
                bots.get(..count).unwrap_or(&[]),
                outs.get_mut(..count).unwrap_or(&mut []),
                state,
            );
        }
    }
}

#[inline(always)]
fn vert_channel_batch_impl(job: VertChannelJob<'_>) {
    let VertChannelJob {
        maps,
        x0,
        cols,
        batch,
        batch_rows,
        width,
    } = job;
    let base = isize::try_from(batch * BAND_ROWS).unwrap_or(isize::MAX);
    // The recursion starts `RADIUS - 1` rows above the plane; the first batch
    // carries that warm-up, every later batch resumes its persisted state.
    let start = if batch == 0 { 1 - RADIUS } else { base };
    let end = base.saturating_add(isize::try_from(batch_rows).unwrap_or(0));
    for map in maps.into_iter().flatten() {
        let VertMap { rows, state, out } = map;
        let mut n = start;
        while n < end {
            let top = rows.row(n - RADIUS - 1);
            let bottom = rows.row(n + RADIUS - 1);
            let top = top.get(x0..x0 + cols).unwrap_or(&[]);
            let bottom = bottom.get(x0..x0 + cols).unwrap_or(&[]);
            // Warm-up rows (`n < base`, first batch only) advance the state
            // without emitting; `try_from` filters them.
            #[allow(unsafe_code)]
            let out_row = usize::try_from(n - base).ok().and_then(|local| {
                // SAFETY: this strip's `x0 .. x0 + cols` columns are its own —
                // the strip partition is disjoint — and `local` is within the
                // batch the out slot was sized for.
                unsafe { out.window(local * width + x0, cols) }
            });
            vertical_row(top, bottom, state, out_row);
            n += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blur::Blur;
    use crate::executor::{ScopedThreadExecutor, SerialExecutor};

    /// The former full-plane walk, kept as the test oracle: blur every moment
    /// map whole, then pool fixed row bands in band order.
    fn naive_channel_terms(
        reference: &ReferenceScale,
        retention: ReferenceRetention,
        xyb: &[Vec<f32>; 3],
        width: usize,
        height: usize,
        executor: &dyn BandExecutor,
    ) -> [ChannelTerms; 3] {
        let pixels = width * height;
        let mut mu2 = vec![0.0f32; pixels];
        let mut s22 = vec![0.0f32; pixels];
        let mut s12 = vec![0.0f32; pixels];
        let mut ref_mu = vec![0.0f32; pixels];
        let mut ref_s11 = vec![0.0f32; pixels];
        let mut channels = [ChannelTerms::default(); 3];
        for (c, terms) in channels.iter_mut().enumerate() {
            let img1 = reference.xyb.get(c).map_or(&[][..], Vec::as_slice);
            let img2 = xyb.get(c).map_or(&[][..], Vec::as_slice);
            let mut blur = Blur::new();
            blur.blur_plane(img2, &mut mu2, width, height, executor);
            blur.blur_product_plane(img2, img2, &mut s22, width, height, executor);
            blur.blur_product_plane(img1, img2, &mut s12, width, height, executor);
            let (mu1, s11): (&[f32], &[f32]) = match retention {
                ReferenceRetention::Moments => (
                    reference
                        .mu
                        .as_ref()
                        .and_then(|m| m.get(c))
                        .map_or(&[][..], Vec::as_slice),
                    reference
                        .s11
                        .as_ref()
                        .and_then(|m| m.get(c))
                        .map_or(&[][..], Vec::as_slice),
                ),
                ReferenceRetention::PlanesOnly => {
                    blur.blur_plane(img1, &mut ref_mu, width, height, executor);
                    blur.blur_product_plane(img1, img1, &mut ref_s11, width, height, executor);
                    (&ref_mu, &ref_s11)
                }
            };
            let mut total = MapSums::default();
            for band in 0..crate::bands::band_count(height) {
                let mut partial = MapSums::default();
                accumulate_band(
                    &MomentBands {
                        img1: band_of(img1, band, width * BAND_ROWS),
                        mu1: band_of(mu1, band, width * BAND_ROWS),
                        s11: band_of(s11, band, width * BAND_ROWS),
                        img2: band_of(img2, band, width * BAND_ROWS),
                        mu2: band_of(&mu2, band, width * BAND_ROWS),
                        s22: band_of(&s22, band, width * BAND_ROWS),
                        s12: band_of(&s12, band, width * BAND_ROWS),
                    },
                    &mut partial,
                );
                total.add(&partial);
            }
            *terms = ChannelTerms::from_sums(&total, pixels);
        }
        channels
    }

    fn plane(seed: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = u32::try_from(i)
                    .unwrap_or(0)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed);
                #[allow(clippy::cast_possible_truncation)]
                let v = (f64::from(x % 2003) / 2003.0) as f32;
                v
            })
            .collect()
    }

    fn scale_for(width: usize, height: usize, retained: bool) -> (ReferenceScale, [Vec<f32>; 3]) {
        let pixels = width * height;
        let xyb_ref: [Vec<f32>; 3] =
            core::array::from_fn(|c| plane(u32::try_from(c).unwrap_or(0) * 101 + 7, pixels));
        let candidate: [Vec<f32>; 3] =
            core::array::from_fn(|c| plane(u32::try_from(c).unwrap_or(0) * 211 + 31, pixels));
        let (mu, s11) = if retained {
            let mut blur = Blur::new();
            let mut mu: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0; pixels]);
            let mut s11: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0; pixels]);
            for ((p, mu), s11) in xyb_ref.iter().zip(mu.iter_mut()).zip(s11.iter_mut()) {
                blur.blur_plane(p, mu, width, height, &SerialExecutor);
                blur.blur_product_plane(p, p, s11, width, height, &SerialExecutor);
            }
            (Some(mu), Some(s11))
        } else {
            (None, None)
        };
        (
            ReferenceScale {
                width,
                height,
                xyb: xyb_ref,
                mu,
                s11,
            },
            candidate,
        )
    }

    #[test]
    fn the_streamed_walk_matches_the_full_plane_walk_bit_for_bit() {
        for &(width, height) in &[
            (8usize, 4usize),
            (8, 6),
            (8, 8),
            (20, 100),
            (37, 130),
            (64, 64),
            (100, 20),
            (33, 40),
            (129, 65),
            (96, 96),
            (200, 32),
        ] {
            for retention in [ReferenceRetention::Moments, ReferenceRetention::PlanesOnly] {
                let retained = retention == ReferenceRetention::Moments;
                let (reference, candidate) = scale_for(width, height, retained);
                let naive = naive_channel_terms(
                    &reference,
                    retention,
                    &candidate,
                    width,
                    height,
                    &SerialExecutor,
                );
                let mut scratch = Scratch::default();
                let serial = channel_terms(
                    &mut scratch,
                    &reference,
                    retention,
                    &candidate,
                    width,
                    height,
                    &SerialExecutor,
                );
                assert_eq!(serial, naive, "{width}x{height} {retention:?} serial");
                let threaded = channel_terms(
                    &mut scratch,
                    &reference,
                    retention,
                    &candidate,
                    width,
                    height,
                    &ScopedThreadExecutor { workers: 3 },
                );
                assert_eq!(threaded, naive, "{width}x{height} {retention:?} threaded");
            }
        }
    }

    #[test]
    fn scratch_reuse_across_differing_scales_does_not_change_results() {
        // A larger scale followed by a smaller one reuses (and truncates)
        // rings and strip states; results must match a fresh scratch.
        let mut scratch = Scratch::default();
        for &(width, height) in &[(129, 65), (37, 130), (64, 64), (8, 6)] {
            let (reference, candidate) = scale_for(width, height, true);
            let reused = channel_terms(
                &mut scratch,
                &reference,
                ReferenceRetention::Moments,
                &candidate,
                width,
                height,
                &SerialExecutor,
            );
            let fresh = channel_terms(
                &mut Scratch::default(),
                &reference,
                ReferenceRetention::Moments,
                &candidate,
                width,
                height,
                &SerialExecutor,
            );
            assert_eq!(reused, fresh, "{width}x{height}");
        }
    }
}
