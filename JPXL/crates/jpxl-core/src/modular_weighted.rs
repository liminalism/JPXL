//! The self-correcting (weighted) predictor, 18181-1 H.5.
//!
//! Shared between `jpxl-decode` (which drives it during the raster-scan
//! reconstruction) and `jpxl-encode` (Phase 4A: scoring the predictor as a
//! candidate during MA-tree topology search). The state machine and its
//! resolved spec ambiguities (see the `EXPERIMENT_*` constants) live in
//! exactly one place so the two call sites cannot drift apart -- this is not
//! a port of anything external, it is this project's own clean-room H.5
//! resolution, moved from `jpxl-decode::modular::weighted` to a shared home.
//!
//! Bitstream reading of the `WPHeader` bundle (Table H.5) stays in
//! `jpxl-decode` (only a decoder parses bits); this module only has the
//! decoded/default header shape and the prediction math.
//!
//! ```text
//! Table H.5 — WPHeader bundle
//! condition      type    default  name
//!                Bool()  true     default_wp
//! !default_wp    u(5)    16       wp_p1
//! !default_wp    u(5)    10       wp_p2
//! !default_wp    u(5)     7       wp_p3a
//! !default_wp    u(5)     7       wp_p3b
//! !default_wp    u(5)     7       wp_p3c
//! !default_wp    u(5)     0       wp_p3d
//! !default_wp    u(5)     0       wp_p3e
//! !default_wp    u(4)    13       wp_w0
//! !default_wp    u(4)    12       wp_w1
//! !default_wp    u(4)    12       wp_w2
//! !default_wp    u(4)    12       wp_w3
//! ```
//!
//! # What makes this predictor different
//!
//! Predictor 6 is not a function of the neighbouring *samples* alone; it is a
//! function of the neighbouring *prediction errors*. H.5.1 requires it to be
//! invoked for **every** sample of a channel, including samples whose MA leaf
//! selected a different predictor, because
//!
//! * its `max_error` output is property 15 of the MA context model (H.4.1), and
//! * its error state has to stay in step with the raster scan; skipping a
//!   sample would leave `err[i]_W` holding a value from two samples ago.
//!
//! So the caller must invoke [`WeightedState::predict`] before every sample
//! and [`WeightedState::update`] after every sample, unconditionally.
//!
//! # The error state
//!
//! Two quantities are carried per already-processed sample:
//!
//! * `true_err`, a signed value: `NarrowToI32(prediction - (true_value << 3))`,
//! * `err[i]` for `i` in `[0, 4)`, a magnitude:
//!   `(abs(subpred[i] - (true_value << 3)) + 3) >> 3`.
//!
//! `predict` reads them at `W`, `N`, `NW`, `NE` and `WW`, which spans exactly
//! two raster rows, so [`WeightedState`] keeps two rows and rotates them.
//!
//! H.5.2 substitutes at the edges, and the two substitutions are *different*:
//! a missing `W`, `N` or `WW` contributes 0, while a missing `NW` or `NE`
//! contributes the value at `N` (which is itself 0 on the first row).
//!
//! # Arithmetic width
//!
//! `true_err` is narrowed to 32 bits by the spec itself. Everything derived
//! from it is evaluated in `i64`, which is what H.1 says the predictor
//! computations need — with one exception. The final
//! `s * ((1 << 24) Idiv sum_weights)` can reach ~2^62 for extreme sample
//! values, which is inside `i64` but with no headroom at all, so that single
//! product is taken in `i128`. The result is identical whenever `i64` would
//! not have overflowed, and neither caller can panic on it.

use std::sync::OnceLock;

use crate::error::Result;
use crate::limits::AllocGuard;

/// Whether `true_err` is derived from the clamped prediction.
///
/// H.5.1 says `true_err = NarrowToI32(prediction - (true value << 3))`, and
/// H.5.2 computes `prediction`, then conditionally clamps it. Whether "the
/// prediction" means the clamped value is the question.
///
/// **RESOLVED (slice 7): clamped.** Setting this to `false` breaks fixtures
/// 08, 11, 12 and 13, which are otherwise bit-exact against `djxl`.
pub const EXPERIMENT_TRUE_ERR_USES_CLAMPED: bool = true;

/// Which comparison H.5.2's `max_error` walk uses.
/// 0 = `abs(x) > abs(max)` (the clause as transcribed), 1 = `x < max`
/// (minimum), 2 = `x > max` (maximum), 3 = `abs(x) >= abs(max)`.
///
/// **RESOLVED (slice 8): 0, the clause as written.** Slice 7 recorded an
/// apparent contradiction — fixture 10 seemed to need a plain minimum — but
/// that was a symptom, not a cause: the `true_err` values fed into the walk
/// were wrong because of the H.5.2 clamp guard (which is XOR, not a
/// product — see `_H52_CLAMP_GUARD_IS_XOR`).
/// With the clamp corrected, rule 0 decodes all nine handmade fixtures
/// bit-exactly, and rules 1, 2 and 3 each break at least one.
pub const EXPERIMENT_MAX_ERROR_RULE: u32 = 0;

/// H.5.2's clamp guard is **XOR**, not multiplication.
///
/// The published clause reads
///
/// ```text
/// // if true_err_N, true_err_W and true_err_NW don't have the same sign
/// if (((true_err_N ^ true_err_W) | (true_err_N ^ true_err_NW)) <= 0) {
///     prediction = clamp(prediction, min(W3, N3, NE3), max(W3, N3, NE3));
/// }
/// ```
///
/// Every text rendition available in this repository — `latex/part1.tex`,
/// `part1.md` and the text-only transcription PDF — misreads `^` as `*`,
/// which turns a sign-bit test into a product and makes the clause look
/// defective. It is not: read as XOR it is exactly the prose above.
/// Settled at the original image scan (printed page 50 / scan page 54); see
/// `docs/experiments/2026-08-03-h52-clamp-xor-scan-resolution.md`.
///
/// There is no flip-point here any more, so this is a documentation note
/// rather than a constant.
const _H52_CLAMP_GUARD_IS_XOR: () = ();

/// Which extra term H.5.2 adds to `err_sum` on the last column.
/// 0 = none, 1 = `err[i]_W` (the LaTeX reading), 2 = `err[i]_N`.
///
/// **NOT EXERCISED (slice 7).** All three values decode the same six fixtures
/// bit-exactly and leave the same three failing; only the bit position at
/// which fixture 05 gives up moves (3205 / 3205 / 3201). The LaTeX reading is
/// kept because `part1.md` is unreadable here and the LaTeX is canonical.
pub const EXPERIMENT_ERR_SUM_LAST_COLUMN: u32 = 1;

/// Number of sub-predictors (H.5.1: `subpred[i]` with `i` in `[0, 4)`).
pub const NUM_SUBPREDICTORS: usize = 4;

/// Weight parameters of the self-correcting predictor (18181-1 Table H.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WpHeader {
    /// `wp_p1`, the `subpred[1]` error weight. `u(5)`, default 16.
    pub p1: i64,
    /// `wp_p2`, the `subpred[2]` error weight. `u(5)`, default 10.
    pub p2: i64,
    /// `wp_p3a`..`wp_p3e`, the five `subpred[3]` weights. `u(5)`, defaults
    /// 7, 7, 7, 0, 0.
    pub p3: [i64; 5],
    /// `wp_w0`..`wp_w3`, the per-sub-predictor max weights. `u(4)`, defaults
    /// 13, 12, 12, 12.
    pub w: [i64; NUM_SUBPREDICTORS],
}

impl WpHeader {
    /// The Table H.5 defaults, used when `default_wp` is true.
    #[must_use]
    pub const fn default_wp() -> Self {
        Self {
            p1: 16,
            p2: 10,
            p3: [7, 7, 7, 0, 0],
            w: [13, 12, 12, 12],
        }
    }
}

impl Default for WpHeader {
    fn default() -> Self {
        Self::default_wp()
    }
}

/// The seven neighbouring `true_err`/`err[i]` inputs [`WeightedState::predict`]
/// needs, in the H.5.2 `<< 3` sample domain (`nb.n << 3` etc. is the caller's
/// job, matching how `predict` uses them below).
///
/// A plain data holder, deliberately independent of either crate's own
/// richer neighbour-gathering type (`jpxl-decode`'s `Neighbours` walks a
/// `Channel`; `jpxl-encode`'s walks a `Plane`) -- both convert into this
/// shape at the call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelfCorrectingNeighbours {
    /// `W`: left, or `N`, or 0 at the origin.
    pub w: i64,
    /// `N`: above, or `W` on the first row.
    pub n: i64,
    /// `NW`: above-left, or `W`.
    pub nw: i64,
    /// `NE`: above-right, or `N`.
    pub ne: i64,
    /// `NN`: two above, or `N`.
    pub nn: i64,
    /// `NEE`: above and two right, or `NE`.
    pub nee: i64,
    /// `WW`: two left, or `W`.
    pub ww: i64,
}

/// One sample's worth of self-correcting predictor output (H.5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WeightedPrediction {
    /// The prediction before H.5.2's sign-disagreement clamp, kept so the
    /// slice-7 experiment can ask which one `true_err` is derived from.
    pub unclamped: i64,
    /// The `prediction` value, in the `<< 3` domain. Table H.3 row 6 turns it
    /// into a sample estimate with `(prediction + 3) >> 3`.
    pub prediction: i64,
    /// Property 15 of Table H.4: the largest-magnitude neighbouring `true_err`.
    pub max_error: i32,
    /// The four sub-predictions, kept so `update` can derive `err[i]`.
    pub subpred: [i64; NUM_SUBPREDICTORS],
}

/// Per-sample error state carried across the raster scan (H.5.1).
///
/// H.5.2 reduces every `err_sum` modulo `2^32`, and `Umod 2^32` is a ring
/// homomorphism for `+`, so storing each `err[i]` already reduced to `u32` is
/// bit-identical while halving the two-row rolling buffer from 40 to 20 bytes
/// per pixel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ErrorEntry {
    /// `NarrowToI32(prediction - (true_value << 3))`.
    true_err: i32,
    /// `((abs(subpred[i] - (true_value << 3)) + 3) >> 3) Umod 2^32`.
    err: [u32; NUM_SUBPREDICTORS],
}

/// How many low `err_sum` values the exact weight table covers per
/// sub-predictor.
///
/// Every entry is computed by [`error2weight`] itself, so the table is exact
/// for any length; the length only decides how often the scalar path is
/// needed. For `err_sum < 32` the H.5.2 shift is zero (`floor_log2(err_sum + 1)
/// <= 5`), so those entries are exactly `4 + maxweight * ((1 << 24) Idiv
/// (err_sum + 1))` -- a pure function of the sum and the channel's fixed
/// `maxweight`, which the bitstream bounds at [`MAX_WP_WEIGHT`] (15). 512
/// covers the sums a real channel produces almost always; larger sums fall
/// back to the scalar formula.
const WEIGHT_TABLE_LEN: usize = 512;

/// The largest `wp_w*` value Table H.5 can encode (`u(4)`).
const MAX_WP_WEIGHT: i64 = 15;

/// Whether a header's weights are in the range the bitstream can produce.
///
/// The weight table is only ever built for such headers: `error2weight`'s
/// `maxweight * reciprocal24(..)` product is an unchecked `i64` multiply that
/// a public (out-of-domain) `WpHeader` could overflow, so an ineligible header
/// keeps the plain scalar path and never touches the cache.
///
/// A header whose `w` is in range but whose `p` fields are not is still
/// eligible: `p` does not reach the table (it only feeds the sub-prediction,
/// whose scalar arithmetic is unchanged).
fn weight_table_eligible(header: &WpHeader) -> bool {
    header.w.iter().all(|&w| (0..=MAX_WP_WEIGHT).contains(&w))
}

/// Process-wide cache of exact `error2weight(err_sum, maxweight)` values for
/// each bitstream-valid `maxweight` in `0..=15` and `err_sum` in `0..512`.
///
/// Every entry is computed by [`error2weight`] once per process, eliminating
/// per-channel 16 KiB heap allocations and 2048-entry rebuilds across groups.
/// Each value is at most `4 + 15 * (1 << 24) < 2^28`, so `u32` is exact.
static WEIGHT_ROWS_BY_MAX: [OnceLock<[u32; WEIGHT_TABLE_LEN]>; 16] =
    [const { OnceLock::new() }; 16];

#[inline]
fn weight_row_for_max(maxweight: i64) -> &'static [u32; WEIGHT_TABLE_LEN] {
    let slot = usize::try_from(maxweight).unwrap_or(0).min(15);
    WEIGHT_ROWS_BY_MAX
        .get(slot)
        .unwrap_or(&WEIGHT_ROWS_BY_MAX[0])
        .get_or_init(|| {
            core::array::from_fn(|sum| {
                let err_sum = u32::try_from(sum).unwrap_or(u32::MAX);
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "for maxweight <= 15, error2weight <= 4 + 15 * 2^24 < 2^28 < u32::MAX"
                )]
                let w = error2weight(err_sum, maxweight) as u32;
                w
            })
        })
}

/// Exact H.5.2 weights for small `err_sum`, borrowing the process-wide
/// per-`maxweight` rows (zero heap allocation, zero per-channel rebuild).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WeightTable {
    rows: [&'static [u32; WEIGHT_TABLE_LEN]; NUM_SUBPREDICTORS],
}

impl WeightTable {
    fn new(header: &WpHeader) -> Self {
        Self {
            rows: [
                weight_row_for_max(header.w[0]),
                weight_row_for_max(header.w[1]),
                weight_row_for_max(header.w[2]),
                weight_row_for_max(header.w[3]),
            ],
        }
    }

    /// The four weights for the four truncated sums, or `None` if any sum is
    /// out of the table's range (one OR over all four, then one branch).
    #[inline(always)]
    fn lookup(&self, sums: [u32; NUM_SUBPREDICTORS]) -> Option<[i64; NUM_SUBPREDICTORS]> {
        let any = sums[0] | sums[1] | sums[2] | sums[3];
        if (any as usize) >= WEIGHT_TABLE_LEN {
            return None;
        }
        #[allow(
            clippy::indexing_slicing,
            reason = "bitmask & (WEIGHT_TABLE_LEN - 1) keeps index strictly < 512"
        )]
        Some([
            i64::from(self.rows[0][(sums[0] as usize) & (WEIGHT_TABLE_LEN - 1)]),
            i64::from(self.rows[1][(sums[1] as usize) & (WEIGHT_TABLE_LEN - 1)]),
            i64::from(self.rows[2][(sums[2] as usize) & (WEIGHT_TABLE_LEN - 1)]),
            i64::from(self.rows[3][(sums[3] as usize) & (WEIGHT_TABLE_LEN - 1)]),
        ])
    }
}

/// Pre-resolved small-`err_sum` weight table handle for a channel's fixed
/// [`WpHeader`], passed into [`WeightedState::predict_interior`] to avoid
/// per-pixel `OnceLock` checks.
#[derive(Debug, Clone, Copy)]
pub struct WpWeightTables(WeightTable);

impl WpWeightTables {
    /// Resolves process-wide weight rows for `header` if its `w` fields are in
    /// the bitstream `u(4)` range. Zero allocation.
    #[must_use]
    pub fn for_header(header: &WpHeader) -> Option<Self> {
        if weight_table_eligible(header) {
            Some(Self(WeightTable::new(header)))
        } else {
            None
        }
    }
}

/// `Umod (1 << 32)` of an H.5.1 error magnitude.
///
/// H.5.2 applies that modulus to `err_sum`, the sum of five such magnitudes.
/// Wrapping the individual terms into the same modulus and adding with
/// `wrapping_add` is exactly the same value as summing in `u64` and truncating
/// once, because `Umod` is a ring homomorphism for `+`.
#[inline]
fn umod32(v: u64) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "H.5.2 specifies `Umod (1 << 32)` on err_sum; truncation is the operation"
    )]
    {
        v as u32
    }
}

/// The rolling error state of the self-correcting predictor for one channel.
///
/// Create one per channel — the state is defined in terms of that channel's
/// own neighbours and must not leak across channels.
#[derive(Debug, Clone)]
pub struct WeightedState {
    width: u32,
    /// Errors of the row above the current one; empty semantics on row 0 are
    /// carried by `has_prev`.
    prev: Vec<ErrorEntry>,
    /// Errors of the current row, filled left to right.
    curr: Vec<ErrorEntry>,
    has_prev: bool,
    /// Exact small-`err_sum` weights for the first `maxweight` vector seen,
    /// built lazily on the first in-range `predict` (so a tiny plane, or one
    /// whose sums are always large, never pays for it).
    ///
    /// The table depends only on `WpHeader::w` (the `error2weight` maximum
    /// weights) and is validated against it exactly, so any other header --
    /// including malicious out-of-range values -- simply declines the fast
    /// path and uses the scalar formula.
    ///
    /// `predict` takes `&self` (the decoder's palette path holds the state
    /// behind a shared reference), hence the interior cell.
    weights: OnceLock<([i64; NUM_SUBPREDICTORS], WeightTable)>,
}

impl WeightedState {
    /// Allocates state for a channel `width` samples across.
    ///
    /// Two rows of error entries are charged to `guard` before allocation.
    /// Small-`err_sum` weights are shared process-wide per `maxweight`, so no
    /// per-channel weight table is allocated.
    ///
    /// # Errors
    ///
    /// [`JpxlError::LimitExceeded`](crate::JpxlError::LimitExceeded) if the
    /// two rows would exceed the guard's budget.
    pub fn new(width: u32, guard: &mut AllocGuard) -> Result<Self> {
        let bytes = u64::from(width)
            .saturating_mul(size_of::<ErrorEntry>() as u64)
            .saturating_mul(2);
        guard.charge(bytes)?;
        let len = width as usize;
        Ok(Self {
            width,
            prev: vec![ErrorEntry::default(); len],
            curr: vec![ErrorEntry::default(); len],
            has_prev: false,
            weights: OnceLock::new(),
        })
    }

    /// The `true_err` of the sample to the west, or 0 if it does not exist.
    fn true_err_w(&self, x: u32) -> i64 {
        if x > 0 {
            i64::from(
                self.curr
                    .get(x as usize - 1)
                    .copied()
                    .unwrap_or_default()
                    .true_err,
            )
        } else {
            0
        }
    }

    /// The `true_err` of the sample to the north, or 0 on the first row.
    fn true_err_n(&self, x: u32) -> i64 {
        if self.has_prev {
            i64::from(
                self.prev
                    .get(x as usize)
                    .copied()
                    .unwrap_or_default()
                    .true_err,
            )
        } else {
            0
        }
    }

    /// The `true_err` to the north-west, falling back to `N` (H.5.2).
    fn true_err_nw(&self, x: u32) -> i64 {
        if x > 0 && self.has_prev {
            i64::from(
                self.prev
                    .get(x as usize - 1)
                    .copied()
                    .unwrap_or_default()
                    .true_err,
            )
        } else {
            self.true_err_n(x)
        }
    }

    /// The `true_err` to the north-east, falling back to `N` (H.5.2).
    fn true_err_ne(&self, x: u32) -> i64 {
        if x + 1 < self.width && self.has_prev {
            i64::from(
                self.prev
                    .get(x as usize + 1)
                    .copied()
                    .unwrap_or_default()
                    .true_err,
            )
        } else {
            self.true_err_n(x)
        }
    }

    fn err_w(&self, x: u32, i: usize) -> u64 {
        if x > 0 {
            u64::from(
                self.curr
                    .get(x as usize - 1)
                    .and_then(|e| e.err.get(i))
                    .copied()
                    .unwrap_or(0),
            )
        } else {
            0
        }
    }

    fn err_ww(&self, x: u32, i: usize) -> u64 {
        if x > 1 {
            u64::from(
                self.curr
                    .get(x as usize - 2)
                    .and_then(|e| e.err.get(i))
                    .copied()
                    .unwrap_or(0),
            )
        } else {
            0
        }
    }

    fn err_n(&self, x: u32, i: usize) -> u64 {
        if self.has_prev {
            u64::from(
                self.prev
                    .get(x as usize)
                    .and_then(|e| e.err.get(i))
                    .copied()
                    .unwrap_or(0),
            )
        } else {
            0
        }
    }

    fn err_nw(&self, x: u32, i: usize) -> u64 {
        if x > 0 && self.has_prev {
            u64::from(
                self.prev
                    .get(x as usize - 1)
                    .and_then(|e| e.err.get(i))
                    .copied()
                    .unwrap_or(0),
            )
        } else {
            self.err_n(x, i)
        }
    }

    fn err_ne(&self, x: u32, i: usize) -> u64 {
        if x + 1 < self.width && self.has_prev {
            u64::from(
                self.prev
                    .get(x as usize + 1)
                    .and_then(|e| e.err.get(i))
                    .copied()
                    .unwrap_or(0),
            )
        } else {
            self.err_n(x, i)
        }
    }

    /// The current-row error entry at `idx`, or the zero entry if it does not
    /// exist. The zero fallback is exactly what the H.5.2 edge substitutions
    /// need for a missing `W`/`WW`, and it matches the `.get(..)` guards the
    /// scalar accessors use.
    fn curr_entry(&self, idx: usize) -> ErrorEntry {
        self.curr.get(idx).copied().unwrap_or_default()
    }

    /// The previous-row error entry at `idx`, or the zero entry if it does not
    /// exist (only reachable for out-of-range `x`).
    fn prev_entry(&self, idx: usize) -> ErrorEntry {
        self.prev.get(idx).copied().unwrap_or_default()
    }

    /// Scratch accessor for slice-7 oracle experiments: the four neighbouring
    /// `true_err` values and the four `err_sum` values at `x`.
    #[must_use]
    pub fn debug_state(&self, x: u32) -> ([i64; 4], [u64; 4]) {
        let te = [
            self.true_err_w(x),
            self.true_err_n(x),
            self.true_err_nw(x),
            self.true_err_ne(x),
        ];
        let mut sums = [0u64; 4];
        for (i, slot) in sums.iter_mut().enumerate() {
            let mut sum = self.err_n(x, i)
                + self.err_w(x, i)
                + self.err_nw(x, i)
                + self.err_ww(x, i)
                + self.err_ne(x, i);
            if x + 1 == self.width {
                sum += self.err_w(x, i);
            }
            *slot = sum;
        }
        (te, sums)
    }

    /// Computes `prediction`, `max_error` and `subpred[0..4)` for `(x, y)`.
    ///
    /// `nb` must be the H.3 neighbourhood of the same sample in the same
    /// channel; H.5.2's `N3`, `NW3`, ... are exactly those neighbours shifted
    /// left by three.
    ///
    /// Takes `&self`; the small exact weight table is built once on first use
    /// through an interior `OnceLock`, so no caller signature changes.
    #[must_use]
    pub fn predict(
        &self,
        header: &WpHeader,
        nb: &SelfCorrectingNeighbours,
        x: u32,
    ) -> WeightedPrediction {
        let (n3, nw3, ne3, w3, nn3) = (nb.n << 3, nb.nw << 3, nb.ne << 3, nb.w << 3, nb.nn << 3);

        // Gather the two-row error window once. `W` and `WW` come from the
        // current row, `N`, `NW` and `NE` from the row above; a missing cell
        // is the zero entry, which reproduces every H.5.2 edge substitution
        // (missing W/N/WW -> 0, missing NW/NE -> N, itself 0 on row 0).
        let xa = x as usize;
        let w_entry = if x > 0 {
            self.curr_entry(xa - 1)
        } else {
            ErrorEntry::default()
        };
        let ww_entry = if x > 1 {
            self.curr_entry(xa - 2)
        } else {
            ErrorEntry::default()
        };
        let n_entry = if self.has_prev {
            self.prev_entry(xa)
        } else {
            ErrorEntry::default()
        };
        let nw_entry = if x > 0 && self.has_prev {
            self.prev_entry(xa - 1)
        } else {
            n_entry
        };
        let ne_entry = if x + 1 < self.width && self.has_prev {
            self.prev_entry(xa + 1)
        } else {
            n_entry
        };
        let te_w = i64::from(w_entry.true_err);
        let te_n = i64::from(n_entry.true_err);
        let te_nw = i64::from(nw_entry.true_err);
        let te_ne = i64::from(ne_entry.true_err);

        // H.5.2, verbatim.
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((te_w + te_n + te_ne) * header.p1) >> 5),
            w3 - (((te_w + te_n + te_nw) * header.p2) >> 5),
            n3 - ((te_nw * header.p3[0]
                + te_n * header.p3[1]
                + te_ne * header.p3[2]
                + (nn3 - n3) * header.p3[3]
                + (nw3 - w3) * header.p3[4])
                >> 5),
        ];

        // The four err sums, accumulated in `u32` because H.5.2 applies `Umod
        // (1 << 32)` to the total: wrapping `u32` addition is that modulus
        // applied after every step, which is the same value as summing in
        // `u64` and truncating once at the end.
        let mut sums = [0u32; NUM_SUBPREDICTORS];
        let last_column = x + 1 == self.width;
        for (i, sum) in sums.iter_mut().enumerate() {
            // err_sum[i] = (err_N + err_W + err_NW + err_WW + err_NE) Umod 2^32
            let err_w = w_entry.err.get(i).copied().unwrap_or(0);
            let err_n = n_entry.err.get(i).copied().unwrap_or(0);
            *sum = err_n
                .wrapping_add(err_w)
                .wrapping_add(nw_entry.err.get(i).copied().unwrap_or(0))
                .wrapping_add(ww_entry.err.get(i).copied().unwrap_or(0))
                .wrapping_add(ne_entry.err.get(i).copied().unwrap_or(0));
            // H.5.2: on the last column an extra term is added. Which one is
            // EXPERIMENT_ERR_SUM_LAST_COLUMN.
            if last_column {
                *sum = match EXPERIMENT_ERR_SUM_LAST_COLUMN {
                    0 => *sum,
                    1 => sum.wrapping_add(err_w),
                    _ => sum.wrapping_add(err_n),
                };
            }
        }

        // Fast path: when every sum is small, four direct loads from the
        // header-derived exact table replace four `error2weight` calls. The
        // table's entries are produced by `error2weight` itself, so the result
        // is bit-identical; anything out of range, or a header whose weights
        // are outside Table H.5's bitstream range (or differ from the cached
        // one), uses the scalar formula, which stays the oracle.
        let mut weight = [0i64; NUM_SUBPREDICTORS];
        let small = if weight_table_eligible(header) {
            let cached = self
                .weights
                .get_or_init(|| (header.w, WeightTable::new(header)));
            if cached.0 == header.w {
                cached.1.lookup(sums)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(small) = small {
            weight = small;
        } else {
            for (i, slot) in weight.iter_mut().enumerate() {
                *slot = error2weight(
                    sums.get(i).copied().unwrap_or(0),
                    header.w.get(i).copied().unwrap_or(0),
                );
            }
        }

        // Every error2weight result is at least 4, so sum_weights >= 16, hence
        // log_weight >= 5 and the shift below is never negative. The same bound
        // makes the final divisor non-zero.
        let sum_weights: i64 = weight.iter().sum();
        let log_weight = floor_log2(sum_weights.max(1) as u64) + 1;
        let shift = log_weight.saturating_sub(5);
        for slot in &mut weight {
            *slot >>= shift;
        }
        let sum_weights: i64 = weight.iter().sum();
        let divisor = sum_weights.max(1);

        let mut s = (sum_weights >> 1) - 1;
        for (sp, wt) in subpred.iter().zip(weight.iter()) {
            s += sp * wt;
        }
        // Fast `i64` multiply when `|s| < 2^38` (always true for 8..16-bit
        // images: `reciprocal24(divisor) <= 2^24`, so `|s * recip| < 2^62 < i64::MAX`),
        // falling back to exact `i128` for extreme synthetic inputs.
        let recip = reciprocal24(divisor);
        let prediction = if s.unsigned_abs() < (1u64 << 38) {
            (s * recip) >> 24
        } else {
            let wide = (i128::from(s) * i128::from(recip)) >> 24;
            i64::try_from(wide).unwrap_or(i64::MAX)
        };

        // H.5.2's clamp, verbatim: clamp when `true_err_N`, `true_err_W` and
        // `true_err_NW` do not all have the same sign.
        //
        //   if (((true_err_N ^ true_err_W) | (true_err_N ^ true_err_NW)) <= 0)
        //
        // `a ^ b` is negative exactly when the sign bits of `a` and `b`
        // differ, and the `|` propagates that sign bit, so the test fires on a
        // sign disagreement in either pair — and also when both XORs are zero,
        // i.e. when all three errors are bit-identical (which includes the
        // all-zero case). See `_H52_CLAMP_GUARD_IS_XOR`.
        //
        // Width: both operands are `true_err` values, which H.5.1 narrows to
        // 32 bits, held here sign-extended in `i64`. Sign extension preserves
        // the sign bit and preserves zero, so the `i64` XOR has the same sign
        // and the same zero-ness as the `i32` XOR the clause describes; the
        // wider evaluation is exact, not merely close.
        let unclamped = prediction;
        let prediction = if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            prediction.clamp(w3.min(n3).min(ne3), w3.max(n3).max(ne3))
        } else {
            prediction
        };

        // max_error = the neighbouring true_err of largest magnitude, tested in
        // the order W, N, NW, NE with strict `>` so ties keep the earlier one.
        let mut max_error = te_w;
        for candidate in [te_n, te_nw, te_ne] {
            let beats = match EXPERIMENT_MAX_ERROR_RULE {
                0 => candidate.abs() > max_error.abs(),
                1 => candidate < max_error,
                2 => candidate > max_error,
                _ => candidate.abs() >= max_error.abs(),
            };
            if beats {
                max_error = candidate;
            }
        }

        WeightedPrediction {
            unclamped,
            prediction,
            max_error: narrow_to_i32(max_error),
            subpred,
        }
    }

    /// Fast interior-pixel [`Self::predict`] for callers that have already
    /// established `self.has_prev && x >= 2 && x + 1 < self.width as usize`.
    ///
    /// Identical output to [`Self::predict`], skipping all coordinate edge
    /// checks and `OnceLock` lookup by taking a pre-resolved [`WpWeightTables`].
    #[must_use]
    #[inline(always)]
    pub fn predict_interior(
        &self,
        header: &WpHeader,
        tables: Option<&WpWeightTables>,
        nb: &SelfCorrectingNeighbours,
        x: usize,
    ) -> WeightedPrediction {
        if x < 2 || x + 1 >= self.curr.len() || x + 1 >= self.prev.len() {
            return self.predict(header, nb, u32::try_from(x).unwrap_or(u32::MAX));
        }
        #[allow(
            clippy::indexing_slicing,
            reason = "checked x >= 2 and x + 1 < curr.len(), prev.len() immediately above"
        )]
        let (ww_entry, w_entry, nw_entry, n_entry, ne_entry) = (
            &self.curr[x - 2],
            &self.curr[x - 1],
            &self.prev[x - 1],
            &self.prev[x],
            &self.prev[x + 1],
        );

        let (n3, nw3, ne3, w3) = (nb.n << 3, nb.nw << 3, nb.ne << 3, nb.w << 3);
        let te_w = i64::from(w_entry.true_err);
        let te_n = i64::from(n_entry.true_err);
        let te_nw = i64::from(nw_entry.true_err);
        let te_ne = i64::from(ne_entry.true_err);

        let p3_tail = if (header.p3[3] | header.p3[4]) == 0 {
            0
        } else {
            ((nb.nn << 3) - n3) * header.p3[3] + (nw3 - w3) * header.p3[4]
        };
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((te_w + te_n + te_ne) * header.p1) >> 5),
            w3 - (((te_w + te_n + te_nw) * header.p2) >> 5),
            n3 - ((te_nw * header.p3[0] + te_n * header.p3[1] + te_ne * header.p3[2] + p3_tail)
                >> 5),
        ];

        let sums = [
            n_entry.err[0]
                .wrapping_add(w_entry.err[0])
                .wrapping_add(nw_entry.err[0])
                .wrapping_add(ww_entry.err[0])
                .wrapping_add(ne_entry.err[0]),
            n_entry.err[1]
                .wrapping_add(w_entry.err[1])
                .wrapping_add(nw_entry.err[1])
                .wrapping_add(ww_entry.err[1])
                .wrapping_add(ne_entry.err[1]),
            n_entry.err[2]
                .wrapping_add(w_entry.err[2])
                .wrapping_add(nw_entry.err[2])
                .wrapping_add(ww_entry.err[2])
                .wrapping_add(ne_entry.err[2]),
            n_entry.err[3]
                .wrapping_add(w_entry.err[3])
                .wrapping_add(nw_entry.err[3])
                .wrapping_add(ww_entry.err[3])
                .wrapping_add(ne_entry.err[3]),
        ];

        let mut weight = if let Some(small) = tables.and_then(|t| t.0.lookup(sums)) {
            small
        } else {
            [
                error2weight(sums[0], header.w[0]),
                error2weight(sums[1], header.w[1]),
                error2weight(sums[2], header.w[2]),
                error2weight(sums[3], header.w[3]),
            ]
        };

        // Every error2weight >= 4, so sum_weights >= 16 and after shifting
        // `sum_weights` stays in `13..=31` (never zero, always in `1..=64`).
        let sum_weights = weight[0] + weight[1] + weight[2] + weight[3];
        let shift = (floor_log2(sum_weights.cast_unsigned()) + 1).saturating_sub(5);
        weight[0] >>= shift;
        weight[1] >>= shift;
        weight[2] >>= shift;
        weight[3] >>= shift;
        let sum_weights = weight[0] + weight[1] + weight[2] + weight[3];

        let s = ((sum_weights >> 1) - 1)
            + subpred[0] * weight[0]
            + subpred[1] * weight[1]
            + subpred[2] * weight[2]
            + subpred[3] * weight[3];
        let recip = if tables.is_some() {
            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "for eligible headers, shifted sum_weights is strictly in 1..=64"
            )]
            reciprocal24_small(sum_weights as usize)
        } else {
            reciprocal24(sum_weights.max(1))
        };
        let unclamped = if s.unsigned_abs() < (1u64 << 38) {
            (s * recip) >> 24
        } else {
            let wide = (i128::from(s) * i128::from(recip)) >> 24;
            i64::try_from(wide).unwrap_or(i64::MAX)
        };

        let prediction = if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            let lo = w3.min(n3).min(ne3);
            let hi = w3.max(n3).max(ne3);
            unclamped.clamp(lo, hi)
        } else {
            unclamped
        };

        let mut max_error = te_w;
        let mut max_abs = te_w.abs();
        let an = te_n.abs();
        if an > max_abs {
            max_error = te_n;
            max_abs = an;
        }
        let anw = te_nw.abs();
        if anw > max_abs {
            max_error = te_nw;
            max_abs = anw;
        }
        if te_ne.abs() > max_abs {
            max_error = te_ne;
        }

        WeightedPrediction {
            unclamped,
            prediction,
            max_error: narrow_to_i32(max_error),
            subpred,
        }
    }

    /// Records the errors of the sample just processed at `(x, _)`.
    ///
    /// Must be called once per sample, immediately after the sample value is
    /// known and before advancing `x`.
    #[inline(always)]
    pub fn update(&mut self, x: u32, wp: &WeightedPrediction, true_value: i32) {
        let shifted = i64::from(true_value) << 3;
        let source = if EXPERIMENT_TRUE_ERR_USES_CLAMPED {
            wp.prediction
        } else {
            wp.unclamped
        };
        let entry = ErrorEntry {
            true_err: narrow_to_i32(source - shifted),
            err: [
                umod32(
                    wp.subpred[0]
                        .wrapping_sub(shifted)
                        .unsigned_abs()
                        .wrapping_add(3)
                        >> 3,
                ),
                umod32(
                    wp.subpred[1]
                        .wrapping_sub(shifted)
                        .unsigned_abs()
                        .wrapping_add(3)
                        >> 3,
                ),
                umod32(
                    wp.subpred[2]
                        .wrapping_sub(shifted)
                        .unsigned_abs()
                        .wrapping_add(3)
                        >> 3,
                ),
                umod32(
                    wp.subpred[3]
                        .wrapping_sub(shifted)
                        .unsigned_abs()
                        .wrapping_add(3)
                        >> 3,
                ),
            ],
        };
        if let Some(cell) = self.curr.get_mut(x as usize) {
            *cell = entry;
        }
    }

    /// Rotates the current row into the "row above" slot. Call at end of row.
    pub fn advance_row(&mut self) {
        core::mem::swap(&mut self.prev, &mut self.curr);
        for cell in &mut self.curr {
            *cell = ErrorEntry::default();
        }
        self.has_prev = true;
    }

    /// Rotates the current row into the "row above" slot without clearing the
    /// recycled `curr` buffer. Safe whenever the caller runs a full left-to-right
    /// `0..width` raster scan calling `update` at every `x`, since `predict(x)`
    /// only ever reads `curr[x - 1]` and `curr[x - 2]`.
    #[inline(always)]
    pub fn advance_row_unzeroed(&mut self) {
        core::mem::swap(&mut self.prev, &mut self.curr);
        self.has_prev = true;
    }
}

/// `NarrowToI32(x)` of 18181-1 4.2: the low 32 bits read as two's complement.
#[must_use]
#[inline]
pub const fn narrow_to_i32(x: i64) -> i32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "NarrowToI32 is defined as exactly this truncation (18181-1 4.2)"
    )]
    {
        x as i32
    }
}

/// `floor(log2(v))` for `v >= 1`.
const fn floor_log2(v: u64) -> u32 {
    63 - v.leading_zeros()
}

// H.5.2 uses the same truncated quotient for both weight calculations.
#[expect(
    clippy::indexing_slicing,
    reason = "the const loop writes indices 1 through 64 of 128"
)]
const RECIP24_TABLE: [i64; 128] = {
    let mut table = [0; 128];
    let mut i = 1;
    while i <= 64 {
        table[i] = (1 << 24) / i as i64;
        i += 1;
    }
    table
};

/// Branchless `(1 << 24) / d` for `d` proven to lie in `1..=64`.
#[inline(always)]
fn reciprocal24_small(d: usize) -> i64 {
    debug_assert!((1..=64).contains(&d));
    #[expect(
        clippy::indexing_slicing,
        reason = "d & 127 is strictly in 0..128 == RECIP24_TABLE.len()"
    )]
    RECIP24_TABLE[d & 127]
}

#[inline(always)]
fn reciprocal24(d: i64) -> i64 {
    if (1..=64).contains(&d) {
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "checked d in 1..=64 immediately above"
        )]
        return reciprocal24_small(d as usize);
    }
    (1 << 24) / d
}

/// `error2weight(err_sum, maxweight)` of H.5.2.
///
/// ```text
/// shift = floor(log2(err_sum + 1)) - 5;
/// if (shift < 0) shift = 0;
/// return 4 + ((maxweight * ((1 << 24) Idiv ((err_sum >> shift) + 1))) >> shift);
/// ```
///
/// The `+ 1` inside the logarithm is what keeps `err_sum == 0` legal. After
/// the shift the denominator lies in `[1, 64]`, which is the range the H.5.2
/// note relies on for a table-driven implementation.
#[must_use]
#[inline(always)]
pub fn error2weight(err_sum: u32, maxweight: i64) -> i64 {
    let shift = floor_log2(u64::from(err_sum) + 1).saturating_sub(5);
    let denominator = ((err_sum >> shift) + 1) as usize;
    4 + ((maxweight * reciprocal24_small(denominator)) >> shift)
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "hand-written spec vectors read better with direct indexing; a panic \
              in a test is a failing test"
)]
mod tests {
    use super::*;
    use crate::limits::Limits;

    fn guard() -> AllocGuard {
        AllocGuard::new(&Limits::relaxed())
    }

    #[test]
    fn default_header_matches_table_h5() {
        let h = WpHeader::default_wp();
        assert_eq!(h.p1, 16);
        assert_eq!(h.p2, 10);
        assert_eq!(h.p3, [7, 7, 7, 0, 0]);
        assert_eq!(h.w, [13, 12, 12, 12]);
    }

    #[test]
    fn error2weight_hand_computed() {
        // err_sum = 0, maxweight = 13:
        //   shift = floor(log2(1)) - 5 = 0 - 5 -> clamped to 0
        //   denominator = (0 >> 0) + 1 = 1
        //   4 + ((13 * (1<<24)) >> 0) = 4 + 218103808 = 218103812
        assert_eq!(error2weight(0, 13), 4 + 13 * (1 << 24));

        // err_sum = 31, maxweight = 12:
        //   floor(log2(32)) = 5, shift = 0
        //   denominator = 32; (1<<24) Idiv 32 = 524288
        //   4 + 12 * 524288 = 4 + 6291456 = 6291460
        assert_eq!(error2weight(31, 12), 6_291_460);

        // err_sum = 64, maxweight = 12:
        //   floor(log2(65)) = 6, shift = 1
        //   denominator = (64 >> 1) + 1 = 33; (1<<24) Idiv 33 = 508400
        //   4 + ((12 * 508400) >> 1) = 4 + (6100800 >> 1) = 4 + 3050400
        assert_eq!(error2weight(64, 12), 3_050_404);

        // A maxweight of zero still yields the floor of 4.
        assert_eq!(error2weight(12345, 0), 4);
    }

    #[test]
    fn error2weight_denominator_stays_in_the_documented_range() {
        // The H.5.2 note asserts the divisor is an integer in [1, 64]. Prove it
        // across the whole exponent range rather than trusting the note.
        for exp in 0..32u32 {
            for delta in [0u64, 1, 2, 7] {
                let e = (1u64 << exp).saturating_add(delta).min(u64::from(u32::MAX));
                let err_sum = e as u32;
                let shift = floor_log2(u64::from(err_sum) + 1).saturating_sub(5);
                let denominator = u64::from(err_sum >> shift) + 1;
                assert!(
                    (1..=64).contains(&denominator),
                    "err_sum {err_sum} gave denominator {denominator}"
                );
            }
        }
    }

    #[test]
    fn narrow_to_i32_takes_the_low_thirty_two_bits() {
        assert_eq!(narrow_to_i32(0), 0);
        assert_eq!(narrow_to_i32(-1), -1);
        assert_eq!(narrow_to_i32(i64::from(i32::MAX) + 1), i32::MIN);
        assert_eq!(narrow_to_i32(1 << 32), 0);
        assert_eq!(narrow_to_i32((1 << 32) + 5), 5);
    }

    /// The first sample of a channel: no errors exist anywhere, so every
    /// `true_err_*` and `err[i]_*` is zero and the sub-predictors reduce to
    /// their sample terms.
    #[test]
    fn first_sample_reduces_to_the_sample_terms() {
        let state = WeightedState::new(4, &mut guard()).expect("4 wide");
        let h = WpHeader::default_wp();
        // At the origin all neighbours are 0 (H.3), so every subpred is 0.
        let wp = state.predict(&h, &SelfCorrectingNeighbours::default(), 0);
        assert_eq!(wp.subpred, [0, 0, 0, 0]);
        assert_eq!(wp.max_error, 0);
        // All errors zero -> every weight is error2weight(0, w_i).
        // w = [13, 12, 12, 12] -> [4 + 13*2^24, 4 + 12*2^24, ...]
        // sum = 16 + 49*2^24 = 822083600; floor(log2) = 29, log_weight = 30,
        // shift = 25. Each weight >> 25: 218103812>>25 = 6, 201326596>>25 = 5.
        // sum_weights = 6 + 5 + 5 + 5 = 21. s = (21 >> 1) - 1 = 9.
        // s += 0 for every subpred, so s = 9.
        // prediction = (9 * ((1<<24) Idiv 21)) >> 24 = (9 * 798915) >> 24
        //            = 7190235 >> 24 = 0.
        assert_eq!(wp.prediction, 0);
    }

    /// A three-row worked example on a 3-wide channel that asserts the
    /// *error state*, not just the outputs.
    ///
    /// The channel is driven with a constant true value of 8 and a
    /// neighbourhood that is also constant at 8, which makes the arithmetic
    /// hand-checkable while still exercising both rows of state.
    #[test]
    fn error_state_evolves_across_rows() {
        let h = WpHeader::default_wp();
        let mut state = WeightedState::new(3, &mut guard()).expect("3 wide");

        // Row 0, x = 0. No neighbours at all: everything is zero, prediction 0
        // (as proved by `first_sample_reduces_to_the_sample_terms`).
        let wp = state.predict(&h, &SelfCorrectingNeighbours::default(), 0);
        assert_eq!(wp.prediction, 0);
        // True value 8 -> shifted = 64.
        //   true_err = NarrowToI32(0 - 64) = -64
        //   err[i]   = (abs(0 - 64) + 3) >> 3 = 67 >> 3 = 8, for all i
        state.update(0, &wp, 8);
        assert_eq!(state.curr[0].true_err, -64);
        assert_eq!(state.curr[0].err, [8, 8, 8, 8]);

        // Row 0, x = 1. Now W exists. Per H.3 on the first row N = NW = NE =
        // NN = NEE = W, and W = c(0,0) = 8. All neighbours are 8, so
        // W3 = N3 = NE3 = NN3 = NW3 = 64.
        let nb = SelfCorrectingNeighbours {
            w: 8,
            n: 8,
            nw: 8,
            ne: 8,
            nn: 8,
            nee: 8,
            ww: 8,
        };
        // true_err_W = -64; true_err_N = 0 (no row above); true_err_NW and
        // true_err_NE both fall back to N, so both are 0.
        //   subpred[0] = 64 + 64 - 64 = 64
        //   subpred[1] = 64 - (((-64 + 0 + 0) * 16) >> 5) = 64 - (-1024 >> 5)
        //              = 64 - (-32) = 96
        //   subpred[2] = 64 - (((-64 + 0 + 0) * 10) >> 5) = 64 - (-640 >> 5)
        //              = 64 - (-20) = 84
        //     (-640 >> 5 is floor(-20.0) = -20 exactly.)
        //   subpred[3] = 64 - ((0*7 + 0*7 + 0*7 + 0*0 + 0*0) >> 5) = 64
        let wp = state.predict(&h, &nb, 1);
        assert_eq!(wp.subpred, [64, 96, 84, 64]);
        // max_error walks W, N, NW, NE with strict `>`: starts at
        // true_err_W = -64 and nothing beats |-64|, so max_error = -64.
        assert_eq!(wp.max_error, -64);
        state.update(1, &wp, 8);

        // Row 0, x = 2 (the last column) — this is where err_sum double-counts
        // the west error per H.5.2.
        let wp2 = state.predict(&h, &nb, 2);
        // Independently recompute err_sum[0] for x = 2:
        //   err_N = 0 (no row above), err_W = err[0] at x=1, err_NW = err_N = 0,
        //   err_WW = err[0] at x=0 = 8, err_NE = err_N = 0, plus the last
        //   column rule adds err_W again.
        let err_w0 = state.curr[1].err[0];
        let expected_sum = err_w0 + 8 + err_w0;
        // Re-derive weight[0] from that sum and confirm it is what predict used
        // by checking the whole prediction against a manual replay.
        let manual = replay_predict(&state, &h, &nb, 2);
        assert_eq!(wp2.prediction, manual, "err_sum[0] = {expected_sum}");

        // End of row 0: the current row becomes the row above.
        state.advance_row();
        assert!(state.has_prev);
        assert_eq!(state.prev[0].true_err, -64, "row 0 errors are now `N`");
        assert_eq!(
            state.curr[0],
            ErrorEntry::default(),
            "the new current row starts clean"
        );

        // Row 1, x = 0: true_err_N is now the row-0 value, true_err_W is 0
        // (no sample to the west), and true_err_NW falls back to N = -64.
        // true_err_NE is the row-0 value at x = 1.
        let nb_row1 = SelfCorrectingNeighbours {
            w: 8,
            n: 8,
            nw: 8,
            ne: 8,
            nn: 8,
            nee: 8,
            ww: 8,
        };
        let wp3 = state.predict(&h, &nb_row1, 0);
        let te_n = i64::from(state.prev[0].true_err);
        let te_ne = i64::from(state.prev[1].true_err);
        // subpred[1] = N3 - (((true_err_W + true_err_N + true_err_NE) * 16) >> 5)
        //            = 64 - (((0 + te_n + te_ne) * 16) >> 5)
        let te_w = 0i64; // no sample to the west of column 0
        assert_eq!(wp3.subpred[1], 64 - (((te_w + te_n + te_ne) * 16) >> 5));
        // subpred[2] = W3 - (((true_err_W + true_err_N + true_err_NW) * 10) >> 5)
        // with true_err_NW == true_err_N here.
        assert_eq!(wp3.subpred[2], 64 - (((te_w + te_n + te_n) * 10) >> 5));
        // max_error starts at true_err_W = 0 and is beaten by true_err_N.
        assert_eq!(i64::from(wp3.max_error), te_n);
    }

    /// Recomputes `predict`'s prediction from the public formula, independently
    /// of the implementation's loop structure.
    fn replay_predict(
        state: &WeightedState,
        h: &WpHeader,
        nb: &SelfCorrectingNeighbours,
        x: u32,
    ) -> i64 {
        let (n3, nw3, ne3, w3, nn3) = (nb.n << 3, nb.nw << 3, nb.ne << 3, nb.w << 3, nb.nn << 3);
        let te_w = state.true_err_w(x);
        let te_n = state.true_err_n(x);
        let te_nw = state.true_err_nw(x);
        let te_ne = state.true_err_ne(x);
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((te_w + te_n + te_ne) * h.p1) >> 5),
            w3 - (((te_w + te_n + te_nw) * h.p2) >> 5),
            n3 - ((te_nw * h.p3[0]
                + te_n * h.p3[1]
                + te_ne * h.p3[2]
                + (nn3 - n3) * h.p3[3]
                + (nw3 - w3) * h.p3[4])
                >> 5),
        ];
        let mut weight = [0i64; 4];
        for (i, slot) in weight.iter_mut().enumerate() {
            let mut sum = state.err_n(x, i)
                + state.err_w(x, i)
                + state.err_nw(x, i)
                + state.err_ww(x, i)
                + state.err_ne(x, i);
            if x + 1 == state.width {
                sum += state.err_w(x, i);
            }
            *slot = error2weight(sum as u32, h.w[i]);
        }
        let sum: i64 = weight.iter().sum();
        let shift = (floor_log2(sum as u64) + 1) - 5;
        for w in &mut weight {
            *w >>= shift;
        }
        let sum: i64 = weight.iter().sum();
        let mut s = (sum >> 1) - 1;
        for (sp, wt) in subpred.iter().zip(weight.iter()) {
            s += sp * wt;
        }
        let prediction = ((i128::from(s) * i128::from((1i64 << 24) / sum)) >> 24) as i64;
        // H.5.2's XOR clamp guard, written out independently of `predict`'s
        // control flow.
        if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            prediction.clamp(w3.min(n3).min(ne3), w3.max(n3).max(ne3))
        } else {
            prediction
        }
    }

    /// H.5.2's guard is `((true_err_N ^ true_err_W) | (true_err_N ^
    /// true_err_NW)) <= 0`. Three cases matter and this pins all of them:
    /// same sign but different values (no clamp), a sign disagreement
    /// (clamp), and all three bit-identical (clamp, because both XORs are
    /// zero) — the last is the case a product-based reading gets wrong and
    /// the one that fixture 60 turns on.
    #[test]
    fn the_xor_guard_fires_on_mixed_signs_and_on_identical_errors() {
        let h = WpHeader::default_wp();
        let nb = SelfCorrectingNeighbours::default();

        let state_with = |w: i32, n: i32, nw: i32| {
            let mut st = WeightedState::new(2, &mut guard()).expect("2 wide");
            st.curr[0] = ErrorEntry {
                true_err: nw,
                err: [1; 4],
            };
            st.curr[1] = ErrorEntry {
                true_err: n,
                err: [1; 4],
            };
            st.advance_row();
            st.curr[0] = ErrorEntry {
                true_err: w,
                err: [1; 4],
            };
            st
        };

        // Same sign, different magnitudes: both XORs are positive, so the
        // guard does not fire and the prediction is left alone.
        let same_sign = state_with(5, 7, 9);
        let p = same_sign.predict(&h, &nb, 1);
        assert_eq!(p.prediction, p.unclamped, "same-sign errors must not clamp");

        // One sign flipped: `N ^ W` is negative, so the guard fires and the
        // prediction is forced into the degenerate range [0, 0].
        let mixed = state_with(-5, 7, 9);
        assert_eq!(
            mixed.predict(&h, &nb, 1).prediction,
            0,
            "a sign disagreement must clamp"
        );

        // All three identical: both XORs are exactly zero, so the OR is zero
        // and `<= 0` holds. A product-based guard would also fire here for
        // negatives but not for positives, which is the discrepancy that
        // sent slice 7 and 8 chasing an asymmetric clamp.
        for e in [4i32, -4] {
            let identical = state_with(e, e, e);
            let q = identical.predict(&h, &nb, 1);
            assert_eq!(
                q.prediction, 0,
                "identical errors ({e}) must clamp: both XORs are zero"
            );
        }
    }

    #[test]
    fn max_error_picks_the_largest_magnitude_in_w_n_nw_ne_order() {
        let h = WpHeader::default_wp();
        let mut state = WeightedState::new(3, &mut guard()).expect("3 wide");
        state.prev[0] = ErrorEntry {
            true_err: -30,
            err: [0; 4],
        };
        state.prev[1] = ErrorEntry {
            true_err: 7,
            err: [0; 4],
        };
        state.prev[2] = ErrorEntry {
            true_err: 100,
            err: [0; 4],
        };
        state.has_prev = true;
        state.curr[0] = ErrorEntry {
            true_err: 20,
            err: [0; 4],
        };
        // At x = 1: W = 20, N = prev[1] = 7, NW = prev[0] = -30, NE = prev[2]
        // = 100. Largest magnitude is 100.
        let wp = state.predict(&h, &SelfCorrectingNeighbours::default(), 1);
        assert_eq!(wp.max_error, 100);
    }

    /// xorshift64*, a dependency-free deterministic generator for the
    /// differential fuzz below.
    fn next_rand(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn random_true_err(rng: &mut u64) -> i32 {
        match next_rand(rng) % 6 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => 0,
            3 => -1,
            4 => 1,
            _ => next_rand(rng) as i32,
        }
    }

    fn random_entry(rng: &mut u64) -> ErrorEntry {
        let mut err = [0u64; NUM_SUBPREDICTORS];
        for slot in &mut err {
            // Kept below `u64::MAX / 8` so `debug_state`'s plain `+` cannot
            // overflow while still straddling the 2^32 truncation boundary.
            *slot = match next_rand(rng) % 5 {
                0 => 0,
                1 => u64::from(u32::MAX),
                2 => u64::from(u32::MAX) + 1,
                3 => u64::from(u32::MAX) - 1,
                _ => next_rand(rng) % (u64::MAX / 8),
            };
        }
        ErrorEntry {
            true_err: random_true_err(rng),
            err: [
                umod32(err[0]),
                umod32(err[1]),
                umod32(err[2]),
                umod32(err[3]),
            ],
        }
    }

    fn random_i64(rng: &mut u64) -> i64 {
        match next_rand(rng) % 5 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => 0,
            _ => next_rand(rng) as i64,
        }
    }

    fn random_neighbours(rng: &mut u64) -> SelfCorrectingNeighbours {
        // Bounded well inside the `<< 3` domain so the sample terms cannot
        // overflow `i64`; the extremes that matter (`i32` error values, `u64`
        // error magnitudes) are exercised through the error state instead.
        let mut bounded = || ((next_rand(rng) % (1 << 20)) as i64) - (1 << 19);
        SelfCorrectingNeighbours {
            w: bounded(),
            n: bounded(),
            nw: bounded(),
            ne: bounded(),
            nn: bounded(),
            nee: bounded(),
            ww: bounded(),
        }
    }

    /// A straight transcription of the accessor-based (scalar) `predict`, kept
    /// as the oracle for the window-caching version. It reads the state
    /// through the same per-neighbour accessors the pre-optimisation code did,
    /// so the two implementations share no lookup structure.
    fn scalar_predict(
        state: &WeightedState,
        h: &WpHeader,
        nb: &SelfCorrectingNeighbours,
        x: u32,
    ) -> WeightedPrediction {
        let (n3, nw3, ne3, w3, nn3) = (nb.n << 3, nb.nw << 3, nb.ne << 3, nb.w << 3, nb.nn << 3);
        let te_w = state.true_err_w(x);
        let te_n = state.true_err_n(x);
        let te_nw = state.true_err_nw(x);
        let te_ne = state.true_err_ne(x);
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((te_w + te_n + te_ne) * h.p1) >> 5),
            w3 - (((te_w + te_n + te_nw) * h.p2) >> 5),
            n3 - ((te_nw * h.p3[0]
                + te_n * h.p3[1]
                + te_ne * h.p3[2]
                + (nn3 - n3) * h.p3[3]
                + (nw3 - w3) * h.p3[4])
                >> 5),
        ];
        let mut weight = [0i64; NUM_SUBPREDICTORS];
        for (i, slot) in weight.iter_mut().enumerate() {
            let mut sum = state
                .err_n(x, i)
                .wrapping_add(state.err_w(x, i))
                .wrapping_add(state.err_nw(x, i))
                .wrapping_add(state.err_ww(x, i))
                .wrapping_add(state.err_ne(x, i));
            if x + 1 == state.width {
                sum = sum.wrapping_add(match EXPERIMENT_ERR_SUM_LAST_COLUMN {
                    0 => 0,
                    1 => state.err_w(x, i),
                    _ => state.err_n(x, i),
                });
            }
            *slot = error2weight(sum as u32, h.w.get(i).copied().unwrap_or(0));
        }
        let sum_weights: i64 = weight.iter().sum();
        let shift = (floor_log2(sum_weights.max(1) as u64) + 1).saturating_sub(5);
        for slot in &mut weight {
            *slot >>= shift;
        }
        let sum_weights: i64 = weight.iter().sum();
        let mut s = (sum_weights >> 1) - 1;
        for (sp, wt) in subpred.iter().zip(weight.iter()) {
            s += sp * wt;
        }
        let wide = (i128::from(s) * i128::from(reciprocal24(sum_weights.max(1)))) >> 24;
        let unclamped = i64::try_from(wide).unwrap_or(i64::MAX);
        let prediction = if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            unclamped.clamp(w3.min(n3).min(ne3), w3.max(n3).max(ne3))
        } else {
            unclamped
        };
        let mut max_error = te_w;
        for candidate in [te_n, te_nw, te_ne] {
            if candidate.abs() > max_error.abs() {
                max_error = candidate;
            }
        }
        WeightedPrediction {
            unclamped,
            prediction,
            max_error: narrow_to_i32(max_error),
            subpred,
        }
    }

    /// Differential test of the cached-window `predict` against the scalar
    /// transcription, over random widths (including the degenerate 1 and 2 and
    /// a long 257-wide row), random `x` (including one past the last column,
    /// which out-of-order callers can reach), and extreme error/sample values
    /// that exercise the `Umod 2^32` wrap and the `i32` narrowing.
    #[test]
    fn cached_window_predict_matches_scalar_reference() {
        let mut rng = 0x0123_4567_89ab_cdefu64;
        for width in [1u32, 2, 3, 5, 16, 64, 257] {
            let mut state = WeightedState::new(width, &mut guard()).expect("width fits");
            for _ in 0..120 {
                state.has_prev = next_rand(&mut rng).is_multiple_of(2);
                for cell in &mut state.prev {
                    *cell = random_entry(&mut rng);
                }
                for cell in &mut state.curr {
                    *cell = random_entry(&mut rng);
                }
                let h = WpHeader {
                    p1: random_i64(&mut rng) & 0x1f,
                    p2: random_i64(&mut rng) & 0x1f,
                    p3: [
                        random_i64(&mut rng) & 0x1f,
                        random_i64(&mut rng) & 0x1f,
                        random_i64(&mut rng) & 0x1f,
                        random_i64(&mut rng) & 0x1f,
                        random_i64(&mut rng) & 0x1f,
                    ],
                    w: [
                        random_i64(&mut rng) & 0xf,
                        random_i64(&mut rng) & 0xf,
                        random_i64(&mut rng) & 0xf,
                        random_i64(&mut rng) & 0xf,
                    ],
                };
                for x in 0..=width {
                    let nb = random_neighbours(&mut rng);
                    assert_eq!(
                        state.predict(&h, &nb, x),
                        scalar_predict(&state, &h, &nb, x),
                        "width {width}, x {x}"
                    );
                    // debug_state must stay identical to the scalar accessor
                    // view, including its last-column extra W term.
                    let (te, sums) = state.debug_state(x);
                    assert_eq!(
                        te,
                        [
                            state.true_err_w(x),
                            state.true_err_n(x),
                            state.true_err_nw(x),
                            state.true_err_ne(x)
                        ]
                    );
                    for (i, sum) in sums.iter().enumerate() {
                        let mut expected = state
                            .err_n(x, i)
                            .wrapping_add(state.err_w(x, i))
                            .wrapping_add(state.err_nw(x, i))
                            .wrapping_add(state.err_ww(x, i))
                            .wrapping_add(state.err_ne(x, i));
                        if x + 1 == state.width {
                            expected = expected.wrapping_add(state.err_w(x, i));
                        }
                        assert_eq!(*sum, expected, "debug_state sum {i} at x {x}");
                    }
                }
            }
        }
    }

    /// End-to-end differential over a full raster scan: drive both the real
    /// state machine and the scalar reference through `predict`/`update`/
    /// `advance_row` for several rows and compare every step, so the cached
    /// path is checked against the rolling state it is meant to summarise.
    #[test]
    fn cached_window_matches_scalar_over_a_full_scan() {
        let mut rng = 0xdead_beef_cafe_f00du64;
        for width in [1u32, 2, 7, 33] {
            let mut state = WeightedState::new(width, &mut guard()).expect("width fits");
            let h = WpHeader::default_wp();
            for _row in 0..6 {
                for x in 0..width {
                    let nb = random_neighbours(&mut rng);
                    let expected = scalar_predict(&state, &h, &nb, x);
                    let wp = state.predict(&h, &nb, x);
                    assert_eq!(wp, expected, "width {width}, x {x}");
                    let true_value = (next_rand(&mut rng) as i32) % (1 << 16);
                    state.update(x, &wp, true_value);
                }
                state.advance_row();
            }
        }
    }

    /// The table is only a cache: every entry must equal `error2weight`
    /// exactly for headers in Table H.5's bitstream range (the minimum and
    /// maximum legal `w`), and the range edges must hit at the last covered sum
    /// and miss one past it.
    #[test]
    fn weight_table_entries_match_error2weight() {
        let headers = [
            WpHeader::default_wp(),
            WpHeader {
                p1: 0,
                p2: 31,
                p3: [31; 5],
                w: [0, 0, 0, 0],
            },
            WpHeader {
                p1: 31,
                p2: 0,
                p3: [0; 5],
                w: [MAX_WP_WEIGHT; NUM_SUBPREDICTORS],
            },
        ];
        for h in headers {
            assert!(weight_table_eligible(&h));
            let table = WeightTable::new(&h);
            for (i, row) in table.rows.iter().enumerate() {
                let maxweight = h.w[i];
                for (sum, &entry) in row.iter().enumerate() {
                    assert_eq!(
                        i64::from(entry),
                        error2weight(u32::try_from(sum).expect("sum fits"), maxweight),
                        "entry {i}/{sum}"
                    );
                }
            }
            let last = WEIGHT_TABLE_LEN - 1;
            assert!(
                table
                    .lookup([u32::try_from(last).expect("fits"); NUM_SUBPREDICTORS])
                    .is_some(),
                "sum {last} is the last covered one"
            );
            let past = WEIGHT_TABLE_LEN;
            assert!(
                table
                    .lookup([u32::try_from(past).expect("fits"); NUM_SUBPREDICTORS])
                    .is_none(),
                "sum {past} is out of range"
            );
        }
    }

    /// Out-of-domain public headers must not reach the table: the eligibility
    /// check rejects them (so no table is ever built from them, and the table
    /// construction can never introduce a multiply overflow that the scalar
    /// path would not already have), while `predict` still returns through the
    /// untouched scalar path.
    #[test]
    fn out_of_domain_headers_decline_the_weight_table() {
        // Eligibility alone is what guards the extremes; they are never fed to
        // `error2weight` here, whose `maxweight * reciprocal24(..)` product
        // would overflow for them (the pre-existing scalar behaviour).
        for w in [
            [i64::MAX, 0, 0, 0],
            [0, i64::MIN, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, MAX_WP_WEIGHT + 1],
            [0, 0, 0, -1],
        ] {
            let h = WpHeader {
                w,
                ..WpHeader::default_wp()
            };
            assert!(!weight_table_eligible(&h), "w {w:?} must be ineligible");
        }
        assert!(weight_table_eligible(&WpHeader {
            w: [MAX_WP_WEIGHT; NUM_SUBPREDICTORS],
            ..WpHeader::default_wp()
        }));

        // A header just outside the bitstream range still predicts (its
        // `error2weight` calls do not overflow), but never populates the
        // table.
        let outside = WpHeader {
            p1: 0,
            p2: 0,
            p3: [0; 5],
            w: [MAX_WP_WEIGHT + 1, 0, 0, 0],
        };
        let mut state = WeightedState::new(2, &mut guard()).expect("2 wide");
        state.curr[0] = ErrorEntry {
            true_err: 3,
            err: [1, 2, 3, 4],
        };
        state.has_prev = false;
        let nb = SelfCorrectingNeighbours::default();
        let _ = state.predict(&outside, &nb, 1);
        assert!(
            state.weights.get().is_none(),
            "an out-of-domain header must not populate the cache"
        );

        // A legal header in the same state still gets the table.
        let legal = WpHeader::default_wp();
        let _ = state.predict(&legal, &nb, 1);
        assert_eq!(state.weights.get().map(|cached| cached.0), Some(legal.w));
    }

    /// An in-range set returns exactly `error2weight` per position, and a
    /// single out-of-range sum misses the whole lookup (the OR test), in every
    /// position.
    #[test]
    fn weight_table_lookup_is_all_or_nothing() {
        let h = WpHeader::default_wp();
        let table = WeightTable::new(&h);
        let last = u32::try_from(WEIGHT_TABLE_LEN - 1).expect("fits");
        let sums = [last, 0, 17, 5];
        let hit = table.lookup(sums).expect("all sums are in range");
        for ((&got, &sum), &maxweight) in hit.iter().zip(sums.iter()).zip(h.w.iter()) {
            assert_eq!(got, error2weight(sum, maxweight));
        }
        let bad = u32::try_from(WEIGHT_TABLE_LEN).expect("fits");
        assert_eq!(table.lookup([bad, 0, 17, 5]), None);
        assert_eq!(table.lookup([last, bad, 17, 5]), None);
        assert_eq!(table.lookup([last, 0, bad, 5]), None);
        assert_eq!(table.lookup([last, 0, 17, bad]), None);
        assert_eq!(table.lookup([last, 0, 17, u32::MAX]), None);
    }

    /// `predict` validates the cached table against the header's `w`, so a
    /// state that saw one header keeps producing exact weights for another
    /// (including one that differs only in the `p` fields, which the table
    /// does not depend on).
    #[test]
    fn a_state_cached_for_one_header_stays_exact_for_another() {
        let mut state = WeightedState::new(3, &mut guard()).expect("3 wide");
        for x in 0..3 {
            state.curr[x as usize] = ErrorEntry {
                true_err: x + 1,
                err: [1, 2, 3, 4],
            };
            state.prev[x as usize] = ErrorEntry {
                true_err: -x - 1,
                err: [4, 3, 2, 1],
            };
        }
        state.has_prev = true;
        let first = WpHeader::default_wp();
        let second = WpHeader {
            p1: 3,
            p2: 29,
            p3: [1, 2, 3, 4, 5],
            w: [1, 2, 3, 4],
        };
        let nb = SelfCorrectingNeighbours {
            w: 3,
            n: 5,
            nw: 2,
            ne: 7,
            nn: 1,
            nee: 4,
            ww: 6,
        };
        for h in [first, second, first, second] {
            let expected = scalar_predict(&state, &h, &nb, 1);
            assert_eq!(state.predict(&h, &nb, 1), expected, "header {h:?}");
        }
        // The cache still holds the first header's `w`; the mismatch is what
        // sends later calls down the scalar formula.
        assert_eq!(state.weights.get().map(|cached| cached.0), Some(first.w));
    }
}
