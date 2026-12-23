//! The trained entropy model: `Encoder-plan1.md` §9.2 steps 2–5 and §9.3's
//! clusterer, over the raw census the walk already produces.
//!
//! # What is being chosen
//!
//! The wire's entropy model is a context map (pre-context → cluster), one
//! hybrid-uint configuration per cluster, and one distribution per cluster.
//! The writer rebuilds the ANS tables from its own exact token census, so the
//! *levers* are the map and the configurations — this module chooses both
//! from the raw value census and nothing else. Slice 18c also proposes an
//! I.2.2 HF block-context model (thresholds + clustering map); that choice
//! *does* change the event stream, so the caller re-censuses under it and
//! adopts only on an exact `price_codestream` win — the same discipline as
//! §9.4's coefficient-order pass.
//!
//! # Why the refinement bound is one re-census
//!
//! The event stream depends on the block context model and the coefficient
//! orders. Clustering and hybrid-uint alone leave it unchanged, so training
//! them needs no second walk. A proposed custom block context (or custom
//! orders) changes which pre-context each symbol lands in, so the caller
//! walks once under the candidate and trains a fresh model. The loop is
//! closed: one proposal, one re-census, exact-price adopt. The clusterer's
//! own termination is separately bounded: every merge reduces the cluster
//! count by one, so at most `n - 1` merges happen.
//!
//! # Cost model
//!
//! A merge is accepted only when it saves bits under
//! `data + histogram signaling + per-cluster overhead` (§9.3's criterion).
//! Data cost is exact Shannon over the tokens the cluster's best hybrid-uint
//! configuration produces, plus that configuration's raw bits — computed with
//! the same `HybridUintConfig::tokenize` arithmetic the writer uses. The
//! signaling terms are stated estimates (the C.2.5 serialization varies with
//! ANS normalization, which depends on counts the final table build owns);
//! they steer merges, they are not prices, and the oracle suite verifies the
//! streams the trained model produces.

use jpxl_core::varblock::{NUM_ORDER_IDS, natural_coeff_order_ref, order_id_dims};
use jpxl_encode::vardct::ids::{ClusterId, OrderId, PresetId};
use jpxl_encode::vardct::plan::{
    DEFAULT_BLOCK_CTX_MAP, HfBlockContextPlan, HistogramPlan, HybridUintPlan, OrderSet,
    QuantizedFrameIr, SpatialPlan,
};
use jpxl_encode::vardct::{CensusSink, PlanResult, VardctGeometry};
use jpxl_entropy::HybridUintConfig;

/// At most this many QF thresholds in a proposal — each doubles (roughly)
/// `bsize`, and I.2.2 caps `bsize` at `39 * 64`.
const MAX_QF_THRESHOLDS: usize = 3;

/// The candidate hybrid-uint configurations a cluster may use, as
/// `(split_exponent, msb_in_token, lsb_in_token)`. All satisfy C.2.3's
/// `msb + lsb <= split`. The legacy frame-wide `(4, 2, 0)` is included so the
/// trainer can never do worse than slice 12's fixed choice on any cluster.
const CANDIDATE_CONFIGS: &[(u32, u32, u32)] = &[
    (4, 2, 0),
    (0, 0, 0),
    (1, 0, 0),
    (1, 0, 1),
    (2, 0, 0),
    (2, 0, 1),
    (2, 1, 0),
    (3, 0, 0),
    (3, 1, 0),
    (3, 1, 1),
    (3, 2, 0),
    (4, 0, 0),
    (4, 1, 0),
    (4, 1, 1),
    (4, 2, 1),
    (5, 2, 0),
    (6, 2, 0),
];

/// The Fast preset keeps the legacy wire configuration and skips the other
/// hybrid-uint candidates. Full/Quality still search [`CANDIDATE_CONFIGS`].
const FAST_CANDIDATE_CONFIGS: &[(u32, u32, u32)] = &[(4, 2, 0)];

/// Maximum configurations evaluated per context by the G5 bounded finalist.
#[cfg(feature = "g5-bounded-entropy")]
const BOUNDED_CONFIGS: usize = 2;

/// Estimated fixed bits to serialize one histogram (C.2.5 preamble, counts
/// header, ANS bookkeeping).
const HISTOGRAM_FIXED_BITS: f64 = 40.0;

/// Estimated bits per alphabet slot of a serialized histogram.
const HISTOGRAM_PER_SYMBOL_BITS: f64 = 5.5;

/// Estimated context-map and bookkeeping bits each additional cluster costs
/// beyond its histogram (C.2.2 map entropy, hybrid-uint configuration).
const CLUSTER_OVERHEAD_BITS: f64 = 24.0;

/// C.2.2's hard ceiling on distributions per pass.
const MAX_CLUSTERS: usize = 255;

/// How many sorted neighbours each cluster proposes merges with. The sort
/// key is the fingerprint, so nearby entries are the plausible merges —
/// §9.3's bucket idea as a sliding window over one ordering.
const CANDIDATE_WINDOW: usize = 16;

/// The chosen entropy model.
pub(crate) struct TrainedModel {
    /// One cluster per pre-context.
    pub context_map: Vec<ClusterId>,
    /// One distribution per cluster, as token counts under that cluster's
    /// configuration.
    pub histograms: Vec<HistogramPlan>,
    /// One configuration per cluster.
    pub hybrid_uint: Vec<HybridUintPlan>,
}

/// Precomputed `n * log2(n)` for `0..=8192` (64 KiB, L1/L2 resident).
/// Removes divisions and per-bin `f64::log2` calls from `price_merged`, which
/// evaluates tens of thousands of candidate cluster merges per entropy training.
fn n_log2_n_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut v = Vec::with_capacity(8193);
        v.push(0.0);
        for n in 1u32..=8192 {
            let nf = f64::from(n);
            v.push(nf * nf.log2());
        }
        v
    })
}

#[inline]
fn n_log2_n(c: u64, lut: &[f64]) -> f64 {
    if let Ok(idx) = usize::try_from(c)
        && let Some(&val) = lut.get(idx)
    {
        return val;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "counts stay far inside f64's exact range"
    )]
    let cf = c as f64;
    cf * cf.log2()
}

/// Per-config pre-tokenized histogram for exact, allocation-free edge pricing.
///
/// Every field is strictly additive across disjoint merges:
/// `counts[t]` sums per token, `total` sums, and `raw_bits` is an exact integer
/// count of extra bits represented in `f64` (exact up to `2^53`).
#[derive(Clone)]
struct CachedTokens {
    /// Dense token counts up to the highest nonzero token + 1 (no trailing zeros).
    counts: Vec<u64>,
    total: u64,
    raw_bits: f64,
}

impl CachedTokens {
    fn from_values(
        values: &[(u32, u64)],
        config: (u32, u32, u32),
        table: &[(u8, u8)],
    ) -> Option<Self> {
        Self::from_iter(values.iter().copied(), config, table)
    }

    fn from_iter(
        values: impl IntoIterator<Item = (u32, u64)>,
        config: (u32, u32, u32),
        table: &[(u8, u8)],
    ) -> Option<Self> {
        let config = HybridUintConfig::new(config.0, config.1, config.2).ok()?;
        let mut counts = [0u64; 256];
        let mut len = 0usize;
        let mut total = 0u64;
        let mut raw_bits = 0.0f64;
        for (value, count) in values {
            let (index, bits) =
                if let Some(&(token, bits)) = table.get(usize::try_from(value).ok()?) {
                    (usize::from(token), u32::from(bits))
                } else {
                    let split = config.tokenize(value).ok()?;
                    (usize::try_from(split.token).ok()?, split.extra_bits)
                };
            #[allow(
                clippy::cast_precision_loss,
                reason = "counts and bit widths stay far inside f64's exact range"
            )]
            {
                raw_bits += count as f64 * f64::from(bits);
            }
            *counts.get_mut(index)? += count;
            len = len.max(index + 1);
            total += count;
        }
        Some(Self {
            counts: counts.get(..len)?.to_vec(),
            total,
            raw_bits,
        })
    }

    fn price_merged(a: &Self, b: &Self) -> f64 {
        let total = a.total + b.total;
        if total == 0 {
            return 0.0;
        }
        let lut = n_log2_n_table();
        let (short, long) = if a.counts.len() <= b.counts.len() {
            (a.counts.as_slice(), b.counts.as_slice())
        } else {
            (b.counts.as_slice(), a.counts.as_slice())
        };
        let mut sum_c_log2_c = 0.0f64;
        for (&ca, &cb) in short.iter().zip(long.iter()) {
            let c = ca + cb;
            if c > 1 {
                sum_c_log2_c += n_log2_n(c, lut);
            }
        }
        if let Some(tail) = long.get(short.len()..) {
            for &c in tail {
                if c > 1 {
                    sum_c_log2_c += n_log2_n(c, lut);
                }
            }
        }
        let shannon = (n_log2_n(total, lut) - sum_c_log2_c).max(0.0);
        #[allow(
            clippy::cast_precision_loss,
            reason = "alphabet sizes stay small; tokens are logarithmic in value"
        )]
        let signal = HISTOGRAM_FIXED_BITS + HISTOGRAM_PER_SYMBOL_BITS * long.len().max(1) as f64;
        shannon + (a.raw_bits + b.raw_bits) + signal
    }

    fn merge_from(&mut self, other: &Self) {
        if other.counts.len() > self.counts.len() {
            self.counts.resize(other.counts.len(), 0);
        }
        for (dst, &src) in self.counts.iter_mut().zip(&other.counts) {
            *dst += src;
        }
        self.total += other.total;
        self.raw_bits += other.raw_bits;
    }
}

/// Additive sufficient statistics for [`fingerprint`].
#[derive(Clone, Copy, Default)]
struct FingerprintStats {
    total: u64,
    zeros: u64,
    class_sum: f64,
}

impl FingerprintStats {
    fn from_values(values: &[(u32, u64)]) -> Self {
        let mut total = 0u64;
        let mut zeros = 0u64;
        let mut class_sum = 0.0f64;
        for &(v, c) in values {
            total += c;
            if v == 0 {
                zeros += c;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "counts stay far inside f64's exact range"
            )]
            {
                class_sum += f64::from(32 - v.leading_zeros()) * c as f64;
            }
        }
        Self {
            total,
            zeros,
            class_sum,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            total: self.total + other.total,
            zeros: self.zeros + other.zeros,
            class_sum: self.class_sum + other.class_sum,
        }
    }

    fn fingerprint(self) -> (u32, u32) {
        if self.total == 0 {
            return (0, 0);
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "counts stay far inside f64's exact range"
        )]
        let mean_class = self.class_sum / self.total as f64;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "zero fraction is in 0..=1000 and mean_class * 100 is in 0..=3200, both far inside u32"
        )]
        (
            (self.zeros * 1000 / self.total) as u32,
            (mean_class * 100.0).max(0.0) as u32,
        )
    }
}

/// One cluster's state during the merge loop.
#[derive(Clone)]
struct Cluster {
    /// Which pre-contexts it covers (ascending).
    contexts: Vec<usize>,
    /// Raw value counts, ascending by value (empty when `cached` handles all configs).
    values: Vec<(u32, u64)>,
    /// Optional per-candidate-config pre-tokenized counts (exact, additive).
    cached: Option<Vec<CachedTokens>>,
    /// Cost of coding this cluster alone, in bits.
    cost: f64,
    /// The configuration that cost was achieved with.
    config: (u32, u32, u32),
    /// Additive sufficient statistics for `fp`.
    fp_stats: FingerprintStats,
    /// Cached `(zero_permille, mean_class_centis)` fingerprint of `values`.
    fp: (u32, u32),
    /// Bumped on every merge; stale queue entries check it.
    generation: u32,
}

/// Merges two ascending `(value, count)` lists.
fn merge_values(a: &[(u32, u64)], b: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() || j < b.len() {
        match (a.get(i), b.get(j)) {
            (Some(&(va, ca)), Some(&(vb, cb))) if va == vb => {
                out.push((va, ca + cb));
                i += 1;
                j += 1;
            }
            (Some(&(va, ca)), Some(&(vb, _))) if va < vb => {
                out.push((va, ca));
                i += 1;
            }
            (Some(_), Some(&(vb, cb))) => {
                out.push((vb, cb));
                j += 1;
            }
            (Some(&(va, ca)), None) => {
                out.push((va, ca));
                i += 1;
            }
            (None, Some(&(vb, cb))) => {
                out.push((vb, cb));
                j += 1;
            }
            (None, None) => break,
        }
    }
    out
}

// The same coefficient magnitudes recur across neighbouring cluster trials.
// Cache only what pricing consumes. The encoder's tokenizer remains the source
// of both the table and the unbounded tail. No frame data survives a request.
type TokenCosts = Vec<(u8, u8)>;

fn cost_tables() -> &'static [TokenCosts] {
    static TABLES: std::sync::OnceLock<Vec<TokenCosts>> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        CANDIDATE_CONFIGS
            .iter()
            .map(|&(s, m, l)| {
                let Ok(config) = HybridUintConfig::new(s, m, l) else {
                    return Vec::new();
                };
                (0..2048)
                    .map_while(|value| {
                        let split = config.tokenize(value).ok()?;
                        Some((
                            u8::try_from(split.token).ok()?,
                            u8::try_from(split.extra_bits).ok()?,
                        ))
                    })
                    .collect()
            })
            .collect()
    })
}

#[cfg(any(feature = "g5-bounded-entropy", test))]
fn data_cost(values: &[(u32, u64)], config: (u32, u32, u32)) -> Option<f64> {
    price_tokens(values, config, &[])
}

/// Shannon over the token distribution plus the raw bits every value carries.
fn price_tokens(values: &[(u32, u64)], config: (u32, u32, u32), table: &[(u8, u8)]) -> Option<f64> {
    let config = HybridUintConfig::new(config.0, config.1, config.2).ok()?;
    // Every candidate's largest token fits in a byte (checked in tests).
    // Only visit the populated prefix, in the original ascending token order.
    let mut counts = [0u64; 256];
    let mut len = 0;
    let mut total = 0u64;
    let mut raw_bits = 0.0f64;
    for &(value, count) in values {
        let (index, bits) = if let Some(&(token, bits)) = table.get(usize::try_from(value).ok()?) {
            (usize::from(token), u32::from(bits))
        } else {
            let split = config.tokenize(value).ok()?;
            (usize::try_from(split.token).ok()?, split.extra_bits)
        };
        #[allow(
            clippy::cast_precision_loss,
            reason = "counts and bit widths stay far inside f64's exact range"
        )]
        {
            raw_bits += count as f64 * f64::from(bits);
        }
        *counts.get_mut(index)? += count;
        len = len.max(index + 1);
        total += count;
    }
    let token_counts = counts.get(..len)?;
    if total == 0 {
        return Some(0.0);
    }
    let lut = n_log2_n_table();
    let mut sum_c_log2_c = 0.0f64;
    for &c in token_counts {
        if c > 1 {
            sum_c_log2_c += n_log2_n(c, lut);
        }
    }
    let shannon = (n_log2_n(total, lut) - sum_c_log2_c).max(0.0);
    // Alphabet size for the signaling estimate: tokens up to the largest.
    let alphabet = token_counts
        .iter()
        .rposition(|&count| count != 0)
        .map_or(1, |index| {
            u64::try_from(index).unwrap_or(u64::MAX).saturating_add(1)
        });
    #[allow(
        clippy::cast_precision_loss,
        reason = "alphabet sizes stay small; tokens are logarithmic in value"
    )]
    let signal = HISTOGRAM_FIXED_BITS + HISTOGRAM_PER_SYMBOL_BITS * alphabet as f64;
    Some(shannon + raw_bits + signal)
}

/// The cheapest configuration for `values` and its total cost.
#[cfg(test)]
fn best_config(values: &[(u32, u64)]) -> (f64, (u32, u32, u32)) {
    best_config_with(values, CANDIDATE_CONFIGS)
}

fn best_config_with(
    values: &[(u32, u64)],
    candidates: &[(u32, u32, u32)],
) -> (f64, (u32, u32, u32)) {
    let mut best = (f64::INFINITY, (4u32, 2u32, 0u32));
    let tables = cost_tables();
    for (index, &candidate) in candidates.iter().enumerate() {
        // Bounded training ranks a subset in a different order.
        let slot = if CANDIDATE_CONFIGS.get(index) == Some(&candidate) {
            Some(index)
        } else {
            CANDIDATE_CONFIGS.iter().position(|&c| c == candidate)
        };
        let table = slot
            .and_then(|i| tables.get(i))
            .map_or(&[][..], Vec::as_slice);
        if let Some(cost) = price_tokens(values, candidate, table)
            && cost < best.0
        {
            best = (cost, candidate);
        }
    }
    best
}

/// A fingerprint that sorts similar raw distributions near each other: the
/// zero fraction first (the dominant axis for quantized coefficients), then
/// the mean magnitude class.
#[cfg(test)]
fn fingerprint(values: &[(u32, u64)]) -> (u32, u32) {
    let total: u64 = values.iter().map(|&(_, c)| c).sum();
    if total == 0 {
        return (0, 0);
    }
    let zeros = values.iter().find(|&&(v, _)| v == 0).map_or(0, |&(_, c)| c);
    let mean_class: f64 = values
        .iter()
        .map(|&(v, c)| {
            #[allow(
                clippy::cast_precision_loss,
                reason = "counts stay far inside f64's exact range"
            )]
            {
                f64::from(32 - v.leading_zeros()) * c as f64
            }
        })
        .sum::<f64>()
        / {
            #[allow(
                clippy::cast_precision_loss,
                reason = "counts stay far inside f64's exact range"
            )]
            {
                total as f64
            }
        };
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "zero fraction is in 0..=1000 and mean_class * 100 is in 0..=3200, both far inside u32"
    )]
    (
        (zeros * 1000 / total) as u32,
        (mean_class * 100.0).max(0.0) as u32,
    )
}

/// Proposes an I.2.2 HF block-context model from the quantized IR.
///
/// Returns [`HfBlockContextPlan::Default`] when no candidate is expected to
/// beat the default map — the caller then keeps the existing path and stays
/// byte-identical to pre-18c. A non-default proposal is always a *candidate*:
/// the caller re-censuses, retrains, and keeps it only on a strict exact-price
/// win.
///
/// # What is being searched
///
/// Two levers, tried in order:
///
/// 1. **Shape-class trim (no thresholds).** The default map has 15 contexts
///    covering every Order ID; a frame that only uses a few transform shapes
///    never fires the rest. Collapsing unused shape classes shrinks
///    `nb_block_ctx`, which shrinks I.4's pre-context count (`495 × nb`) and
///    the HF context map the entropy trainer has to signal. This is the
///    cheapest density win and needs no QF/LF thresholds.
/// 2. **QF split.** When `HfMul` varies, one QF threshold expands `bsize` and
///    the Y row of the finer band gets its own half of a 16-way map.
///
/// LF thresholds are deferred: alone they rarely amortise the map, and with
/// QF they multiply `bsize` past the break-even point of a single-pass encoder.
pub(crate) fn propose_block_context(
    spatial: &SpatialPlan,
    _quantized: &QuantizedFrameIr,
) -> HfBlockContextPlan {
    let used_shapes = used_shape_classes(spatial);
    let qf_thresholds = propose_qf_thresholds(spatial);

    if qf_thresholds.is_empty() {
        return propose_trimmed_map(&used_shapes);
    }

    // QF path: preserve distinct shape labels when the used shape count fits
    // I.2.2's 16-context ceiling; only coarsen (`base_label / 2`) when needed.
    let n_qf = qf_thresholds.len() + 1;
    let bsize = 39 * n_qf;
    if bsize > 39 * 64 {
        return HfBlockContextPlan::Default;
    }
    let mut used_base_labels = std::collections::BTreeSet::new();
    let mut used_y_labels = std::collections::BTreeSet::new();
    for base in 0..39usize {
        let shape = base % 13;
        if used_shapes.contains(&shape) {
            let lbl = DEFAULT_BLOCK_CTX_MAP.get(base).copied().unwrap_or(0);
            used_base_labels.insert(lbl);
            if base < 13 {
                used_y_labels.insert(lbl);
            }
        }
    }
    let preserve_full_shapes =
        used_base_labels.len() + used_y_labels.len().saturating_mul(n_qf.saturating_sub(1)) <= 16;
    let mut map: Vec<u8> = Vec::with_capacity(bsize);
    if preserve_full_shapes {
        for base in 0..39usize {
            let shape = base % 13;
            let base_label = DEFAULT_BLOCK_CTX_MAP.get(base).copied().unwrap_or(0);
            for qf_band in 0..n_qf {
                let label = if !used_shapes.contains(&shape) {
                    0
                } else if base < 13 && qf_band > 0 {
                    15u8.saturating_add(
                        u8::try_from((qf_band - 1) * 7).unwrap_or(0) + base_label.min(6),
                    )
                } else {
                    base_label
                };
                map.push(label);
            }
        }
    } else {
        for base in 0..39usize {
            let shape = base % 13;
            let base_label = DEFAULT_BLOCK_CTX_MAP.get(base).copied().unwrap_or(0);
            let coarse = base_label / 2; // 0..14 → 0..7
            for qf_band in 0..n_qf {
                let label = if !used_shapes.contains(&shape) {
                    0
                } else if base < 13 && qf_band > 0 {
                    // Y on the fine QF band.
                    8 + coarse
                } else {
                    coarse
                };
                map.push(label);
            }
        }
    }
    densify_inplace(&mut map);
    if map.iter().copied().max().map_or(0, |m| u64::from(m) + 1) > 16 {
        return HfBlockContextPlan::Default;
    }
    HfBlockContextPlan::Custom {
        lf_thresholds: [Vec::new(), Vec::new(), Vec::new()],
        qf_thresholds,
        map,
    }
}

/// Shape classes (`order_id` in `0..13`) the frame's varblocks actually use.
fn used_shape_classes(spatial: &SpatialPlan) -> std::collections::BTreeSet<usize> {
    spatial
        .lf_groups
        .iter()
        .flat_map(|g| g.blocks.iter().map(|b| b.transform.order_id()))
        .collect()
}

/// Trims unused shape classes from the default I.2.2 block-context map before
/// the first census (zero extra walk).
pub(crate) fn propose_trimmed_map_for_spatial(spatial: &SpatialPlan) -> HfBlockContextPlan {
    let used_shapes = used_shape_classes(spatial);
    propose_trimmed_map(&used_shapes)
}

/// Custom map with empty thresholds: keep the default labels of every used
/// shape class and collapse the rest onto context 0, then densify. When the
/// frame only exercises a few Order IDs this drops `nb_block_ctx` well below
/// 15; when every class is used the densified map matches the default and we
/// return [`HfBlockContextPlan::Default`] so the wire stays one bit.
fn propose_trimmed_map(used_shapes: &std::collections::BTreeSet<usize>) -> HfBlockContextPlan {
    if used_shapes.is_empty() || used_shapes.len() >= 13 {
        return HfBlockContextPlan::Default;
    }
    let mut map = DEFAULT_BLOCK_CTX_MAP.to_vec();
    for (base, slot) in map.iter_mut().enumerate() {
        let shape = base % 13;
        if !used_shapes.contains(&shape) {
            *slot = 0;
        }
    }
    densify_inplace(&mut map);
    let nb = map.iter().copied().max().map_or(0, |m| u64::from(m) + 1);
    // No win if we did not actually shrink the context count.
    if nb >= 15 || map.as_slice() == DEFAULT_BLOCK_CTX_MAP.as_slice() {
        return HfBlockContextPlan::Default;
    }
    HfBlockContextPlan::Custom {
        lf_thresholds: [Vec::new(), Vec::new(), Vec::new()],
        qf_thresholds: Vec::new(),
        map,
    }
}

/// Remap labels onto a dense `0..k` in place.
fn densify_inplace(map: &mut [u8]) {
    let mut used: Vec<u8> = map.to_vec();
    used.sort_unstable();
    used.dedup();
    for slot in map.iter_mut() {
        let dense = used
            .iter()
            .position(|&x| x == *slot)
            .and_then(|i| u8::try_from(i).ok())
            .unwrap_or(0);
        *slot = dense;
    }
}

/// Caps multi-preset proposals: each preset multiplies the pre-context
/// count and the HF histogram bundle. Phase 2C raises this from 2 to 4 on
/// multi-group frames whose group-mass variance justifies finer histogram
/// specialization.
const MAX_HF_PRESETS: u32 = 4;

/// Proposes an I.2.6 multi-preset assignment from per-group coefficient
/// mass fingerprints.
///
/// Returns `None` when a split cannot help (single group, uniform mass).
/// Otherwise `(num_hf_presets, group_presets)` with every group assigned
/// a dense preset id in `0..num_hf_presets`. The caller re-censuses under
/// the assignment (I.4's `offset = 495·nb·hfp` depends on it) and adopts
/// only on an exact price win.
pub(crate) fn propose_presets(
    geometry: &VardctGeometry,
    spatial: &SpatialPlan,
    quantized: &QuantizedFrameIr,
) -> Option<(u32, Vec<PresetId>)> {
    let num_groups = usize::try_from(geometry.num_groups()).unwrap_or(0);
    if num_groups < 2 {
        return None;
    }
    let scores: Vec<u64> = (0..num_groups)
        .map(|g| group_mass_score(geometry, spatial, quantized, g as u64))
        .collect();
    let min = scores.iter().copied().min().unwrap_or(0);
    let max = scores.iter().copied().max().unwrap_or(0);
    // A flat score field means every group looks the same to the fingerprint;
    // splitting only pays the extra histogram bank.
    if max == min || max <= min.saturating_add(min / 4) {
        return None;
    }
    let target_k: usize = if num_groups >= 12 && max >= min.saturating_mul(3) {
        4
    } else if num_groups >= 6 && max >= min.saturating_mul(2) {
        3
    } else {
        2
    }
    .min(usize::try_from(MAX_HF_PRESETS).unwrap_or(4))
    .min(num_groups);

    // Compute quantile cutpoints on the sorted scores so each preset receives
    // roughly balanced group mass rather than starving a bucket on outliers.
    let mut sorted = scores.clone();
    sorted.sort_unstable();
    let mut cuts = Vec::with_capacity(target_k.saturating_sub(1));
    for b in 1..target_k {
        let idx = (b * sorted.len()) / target_k;
        if let Some(&cut) = sorted.get(idx) {
            cuts.push(cut);
        }
    }
    cuts.dedup();
    if cuts.is_empty() {
        return None;
    }
    let mut assignment = Vec::with_capacity(num_groups);
    let mut used_buckets = [false; 4];
    for &score in &scores {
        let bucket = cuts.iter().take_while(|&&c| score > c).count().min(3);
        if let Some(slot) = used_buckets.get_mut(bucket) {
            *slot = true;
        }
        assignment.push(PresetId::new(u32::try_from(bucket).unwrap_or(0)));
    }
    // Densify preset IDs in case duplicate cutpoints left an empty bucket.
    let mut remap = [0u32; 4];
    let mut next_id = 0u32;
    for (i, &used) in used_buckets.iter().enumerate() {
        if used {
            if let Some(slot) = remap.get_mut(i) {
                *slot = next_id;
            }
            next_id += 1;
        }
    }
    if next_id < 2 {
        return None;
    }
    for slot in &mut assignment {
        let old = usize::try_from(slot.get()).unwrap_or(0);
        let dense = remap.get(old).copied().unwrap_or(0);
        *slot = PresetId::new(dense);
    }
    Some((next_id, assignment))
}

/// A cheap per-group fingerprint: total absolute HF coefficient mass.
///
/// Groups with heavy residual structure want a different histogram bank from
/// near-flat groups; the absolute mass is enough to seed a two-way split
/// without a second full entropy census.
fn group_mass_score(
    geometry: &VardctGeometry,
    spatial: &SpatialPlan,
    quantized: &QuantizedFrameIr,
    group: u64,
) -> u64 {
    let Some(rect) = geometry.group_rect(group) else {
        return 0;
    };
    let Some(lf_id) = geometry.lf_group_of(group) else {
        return 0;
    };
    let Some(lf_rect) = geometry.lf_group_rect(lf_id) else {
        return 0;
    };
    let index = usize::try_from(lf_id.index()).unwrap_or(usize::MAX);
    let Some(spatial_g) = spatial.lf_groups.get(index) else {
        return 0;
    };
    let Some(quant_g) = quantized.lf_groups.get(index) else {
        return 0;
    };
    let origin_bx = (rect.x0 - lf_rect.x0) / 8;
    let origin_by = (rect.y0 - lf_rect.y0) / 8;
    let blocks_w = rect.width.div_ceil(8);
    let blocks_h = rect.height.div_ceil(8);
    let mut mass = 0u64;
    let mut active_cells = 0u64;
    for (i, block) in spatial_g.blocks.iter().enumerate() {
        let (bx, by) = (block.origin.bx(), block.origin.by());
        if bx < origin_bx || by < origin_by {
            continue;
        }
        let (lx, ly) = (bx - origin_bx, by - origin_by);
        if lx >= blocks_w || ly >= blocks_h {
            continue;
        }
        let Some(coeff) = quant_g.coefficients.get(i) else {
            continue;
        };
        for channel in 0..3usize {
            if let Some(values) = coeff.channel_coeffs(channel) {
                let skip = values.len() / 64;
                active_cells =
                    active_cells.saturating_add(u64::try_from(values.len() - skip).unwrap_or(0));
                for idx in skip..values.len() {
                    let v = values.get(idx).unwrap_or(0);
                    mass = mass.saturating_add(u64::from(v.unsigned_abs()));
                }
            }
        }
    }
    mass.saturating_mul(1024)
        .checked_div(active_cells)
        .unwrap_or(0)
}

/// QF thresholds from the distinct `HfMul` values on the plan. I.4 compares
/// `qf > threshold`, so placing a threshold at a `mul < max_mul` puts higher
/// `mul` values into finer bands. I.2.2's `1 + U32(u(2), 4 + u(3), 12 + u(5),
/// 44 + u(8))` syntax represents thresholds in `1..=300`.
fn propose_qf_thresholds(spatial: &SpatialPlan) -> Vec<u32> {
    const MAX_WIRE_QF_THRESHOLD: u32 = 300;
    let mut muls: Vec<u32> = spatial
        .lf_groups
        .iter()
        .flat_map(|g| g.blocks.iter().map(|b| b.hf_mul.get()))
        .collect();
    muls.sort_unstable();
    muls.dedup();
    if muls.len() < 2 {
        return Vec::new();
    }
    let max_mul = muls.last().copied().unwrap_or(0);
    // Drop `>= max_mul` (leaves an empty top band because nothing is strictly
    // greater) and clamp to I.2.2's wire-representable `1..=300` range.
    muls.retain(|&m| (1..=MAX_WIRE_QF_THRESHOLD).contains(&m) && m < max_mul);
    if muls.len() <= MAX_QF_THRESHOLDS {
        return muls;
    }
    let mut quantiles = Vec::with_capacity(MAX_QF_THRESHOLDS);
    for k in 1..=MAX_QF_THRESHOLDS {
        let idx = (k * muls.len()) / (MAX_QF_THRESHOLDS + 1);
        if let Some(&val) = muls.get(idx) {
            quantiles.push(val);
        }
    }
    quantiles.dedup();
    quantiles
}

/// Trains the model from a raw census (§9.2 steps 2–5).
///
/// # Errors
///
/// Only [`HistogramPlan::new`]'s own rejection of an empty alphabet, which a
/// census with at least one counted event cannot produce.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn train(census: &CensusSink) -> PlanResult<TrainedModel> {
    train_with_configs(census, CANDIDATE_CONFIGS, None, false)
}

/// [`train`] with the per-context and initial-edge cost evaluations spread
/// over `executor` (Phase 42). Same result: those evaluations are independent
/// pure functions and are reduced in index order; the greedy merge that
/// follows is unchanged.
pub(crate) fn train_with_executor(
    census: &CensusSink,
    executor: Option<&jpxl_encode::EncodeExecutor>,
) -> PlanResult<TrainedModel> {
    train_with_configs(census, CANDIDATE_CONFIGS, executor, false)
}

/// Trains the deterministic cluster map with only the legacy hybrid-uint
/// configuration, on an executor (see [`train_with_executor`]). This is used
/// by Fast probes; Full/Quality call [`train_with_executor`] and retain the
/// complete configuration search.
pub(crate) fn train_fast_with_executor(
    census: &CensusSink,
    executor: Option<&jpxl_encode::EncodeExecutor>,
) -> PlanResult<TrainedModel> {
    train_with_configs(census, FAST_CANDIDATE_CONFIGS, executor, false)
}

/// Trains with the legacy configuration plus the cheapest alternative under
/// one frame-wide census ranking during merging, then polishes each surviving
/// final cluster across all [`CANDIDATE_CONFIGS`] (`< 0.5 ms` total over the
/// compact final cluster set) so sparse zero-run and large-magnitude clusters
/// each get their exact optimal HybridUint split.
#[cfg(feature = "g5-bounded-entropy")]
pub(crate) fn train_bounded_with_executor(
    census: &CensusSink,
    executor: Option<&jpxl_encode::EncodeExecutor>,
) -> PlanResult<TrainedModel> {
    let candidates = bounded_candidate_configs(census);
    train_with_configs(census, &candidates, executor, true)
}

#[cfg(feature = "g5-bounded-entropy")]
fn bounded_candidate_configs(census: &CensusSink) -> Vec<(u32, u32, u32)> {
    const DENSE_LEN: usize = 2048;
    let mut dense = [0u64; DENSE_LEN];
    let mut overflow = std::collections::BTreeMap::<u32, u64>::new();
    for index in 0..census.len() {
        let Some(histogram) = census.histogram(jpxl_encode::vardct::ids::PreContextId::new(
            u32::try_from(index).unwrap_or(u32::MAX),
        )) else {
            continue;
        };
        for (value, count) in histogram.iter() {
            if let Ok(idx) = usize::try_from(value)
                && let Some(slot) = dense.get_mut(idx)
            {
                *slot = slot.saturating_add(u64::from(count));
            } else {
                let slot = overflow.entry(value).or_default();
                *slot = slot.saturating_add(u64::from(count));
            }
        }
    }
    let mut values: Vec<(u32, u64)> = Vec::with_capacity(256 + overflow.len());
    for (idx, &count) in dense.iter().enumerate() {
        if count != 0
            && let Ok(v) = u32::try_from(idx)
        {
            values.push((v, count));
        }
    }
    values.extend(overflow);
    let Some(&legacy) = FAST_CANDIDATE_CONFIGS.first() else {
        return Vec::new();
    };
    let mut ranked: Vec<(f64, usize, (u32, u32, u32))> = CANDIDATE_CONFIGS
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(index, candidate)| {
            data_cost(&values, candidate).map(|cost| (cost, index, candidate))
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected = Vec::with_capacity(BOUNDED_CONFIGS);
    selected.push(legacy);
    if let Some((_, _, alternative)) = ranked
        .into_iter()
        .find(|&(_, _, candidate)| candidate != legacy)
    {
        selected.push(alternative);
    }
    selected
}

/// Evaluates `f(0..n)` in index order, on the executor when one is given
/// (Contract A: results are placed by index, so scheduling cannot reorder
/// them).
fn map_in_order<T: Send>(
    executor: Option<&jpxl_encode::EncodeExecutor>,
    n: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    match executor {
        Some(executor) if executor.resources().parallel_groups() && n > 1 => executor
            .map_ordered(n, |i| Ok::<T, core::convert::Infallible>(f(i)))
            .unwrap_or_else(|never| match never {}),
        _ => (0..n).map(f).collect(),
    }
}

fn prepare_cached_tokens(
    values: &[(u32, u64)],
    candidates: &[(u32, u32, u32)],
) -> Option<Vec<CachedTokens>> {
    if candidates.len() > 2 {
        return None;
    }
    let tables = cost_tables();
    let mut out = Vec::with_capacity(candidates.len());
    for (index, &candidate) in candidates.iter().enumerate() {
        let slot = if CANDIDATE_CONFIGS.get(index) == Some(&candidate) {
            Some(index)
        } else {
            CANDIDATE_CONFIGS.iter().position(|&c| c == candidate)
        };
        let table = slot
            .and_then(|i| tables.get(i))
            .map_or(&[][..], Vec::as_slice);
        out.push(CachedTokens::from_values(values, candidate, table)?);
    }
    Some(out)
}

fn best_config_merged(
    ca: &Cluster,
    cb: &Cluster,
    candidates: &[(u32, u32, u32)],
) -> (f64, (u32, u32, u32)) {
    if let (Some(ta), Some(tb)) = (&ca.cached, &cb.cached) {
        let mut best = (f64::INFINITY, (4u32, 2u32, 0u32));
        for ((a, b), &candidate) in ta.iter().zip(tb).zip(candidates) {
            let cost = CachedTokens::price_merged(a, b);
            if cost < best.0 {
                best = (cost, candidate);
            }
        }
        return best;
    }
    let merged = merge_values(&ca.values, &cb.values);
    best_config_with(&merged, candidates)
}

fn best_config_single(
    cached: &[CachedTokens],
    candidates: &[(u32, u32, u32)],
) -> (f64, (u32, u32, u32)) {
    let empty = CachedTokens {
        counts: Vec::new(),
        total: 0,
        raw_bits: 0.0,
    };
    let mut best = (f64::INFINITY, (4u32, 2u32, 0u32));
    for (t, &candidate) in cached.iter().zip(candidates) {
        let cost = CachedTokens::price_merged(t, &empty);
        if cost < best.0 {
            best = (cost, candidate);
        }
    }
    best
}

fn train_with_configs(
    census: &CensusSink,
    candidates: &[(u32, u32, u32)],
    executor: Option<&jpxl_encode::EncodeExecutor>,
    polish_final_configs: bool,
) -> PlanResult<TrainedModel> {
    // Step 1: live pre-contexts, one cluster each. The per-context
    // configuration search is independent per context, so it runs as an
    // ordered map (Phase 42); the cluster list is assembled in context order.
    let mut live_values: Vec<(usize, Vec<(u32, u64)>)> = Vec::new();
    for index in 0..census.len() {
        let Some(histogram) = census.histogram(jpxl_encode::vardct::ids::PreContextId::new(
            u32::try_from(index).unwrap_or(u32::MAX),
        )) else {
            continue;
        };
        let values: Vec<(u32, u64)> = histogram.iter().map(|(v, c)| (v, u64::from(c))).collect();
        if values.is_empty() {
            continue;
        }
        live_values.push((index, values));
    }
    let init_data = map_in_order(executor, live_values.len(), |i| {
        live_values.get(i).map_or_else(
            || {
                (
                    (f64::INFINITY, (4, 2, 0)),
                    None,
                    FingerprintStats::default(),
                )
            },
            |(_, values)| {
                let fp_stats = FingerprintStats::from_values(values);
                if let Some(cached) = prepare_cached_tokens(values, candidates) {
                    let best = best_config_single(&cached, candidates);
                    (best, Some(cached), fp_stats)
                } else {
                    (best_config_with(values, candidates), None, fp_stats)
                }
            },
        )
    });
    let mut clusters: Vec<Cluster> = Vec::with_capacity(live_values.len());
    let mut context_cluster: Vec<Option<usize>> = vec![None; census.len()];
    let mut live_set: std::collections::BTreeSet<((u32, u32), usize)> =
        std::collections::BTreeSet::new();
    for ((index, values), ((cost, config), cached, fp_stats)) in
        live_values.into_iter().zip(init_data)
    {
        let cluster_id = clusters.len();
        if let Some(slot) = context_cluster.get_mut(index) {
            *slot = Some(cluster_id);
        }
        let fp = fp_stats.fingerprint();
        live_set.insert((fp, cluster_id));
        clusters.push(Cluster {
            contexts: vec![index],
            values: if cached.is_some() { Vec::new() } else { values },
            cached,
            cost,
            config,
            fp_stats,
            fp,
            generation: 0,
        });
    }
    if clusters.is_empty() {
        // A frame with no coded events still needs a legal model.
        return Ok(TrainedModel {
            context_map: vec![ClusterId::new(0); census.len()],
            histograms: vec![HistogramPlan::new(vec![1u32])?],
            hybrid_uint: vec![HybridUintPlan {
                split_exponent: 4,
                msb_in_token: 2,
                lsb_in_token: 0,
            }],
        });
    }

    // Step 2: candidate edges between fingerprint neighbours (§9.3's buckets
    // as a window over one sorted order), on a max-saving queue with
    // generation counters. `live_set` maintains the exact ascending
    // `(fingerprint, cluster_id)` order in O(log N) per merge.
    let order: Vec<usize> = live_set.iter().map(|&(_, i)| i).collect();

    #[derive(Clone, Copy)]
    struct MergeEdge {
        saving_key: i64,
        a: usize,
        b: usize,
        gen_a: u32,
        gen_b: u32,
        merged_cost: f64,
        merged_config: (u32, u32, u32),
    }
    impl PartialEq for MergeEdge {
        fn eq(&self, other: &Self) -> bool {
            (self.saving_key, self.a, self.b, self.gen_a, self.gen_b)
                == (other.saving_key, other.a, other.b, other.gen_a, other.gen_b)
        }
    }
    impl Eq for MergeEdge {}
    impl PartialOrd for MergeEdge {
        fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for MergeEdge {
        fn cmp(&self, other: &Self) -> core::cmp::Ordering {
            (self.saving_key, self.a, self.b, self.gen_a, self.gen_b).cmp(&(
                other.saving_key,
                other.a,
                other.b,
                other.gen_a,
                other.gen_b,
            ))
        }
    }

    let mut queue: std::collections::BinaryHeap<MergeEdge> = std::collections::BinaryHeap::new();
    #[allow(
        clippy::cast_possible_truncation,
        reason = "savings are bounded by total census bits, far inside i64 scaled by 256"
    )]
    let push_edge = |queue: &mut std::collections::BinaryHeap<MergeEdge>,
                     clusters: &[Cluster],
                     a: usize,
                     b: usize| {
        let (Some(ca), Some(cb)) = (clusters.get(a), clusters.get(b)) else {
            return;
        };
        let (merged_cost, merged_config) = best_config_merged(ca, cb, candidates);
        let saving = ca.cost + cb.cost + CLUSTER_OVERHEAD_BITS - merged_cost;
        if saving > 0.0 {
            queue.push(MergeEdge {
                saving_key: (saving * 256.0) as i64,
                a,
                b,
                gen_a: ca.generation,
                gen_b: cb.generation,
                merged_cost,
                merged_config,
            });
        }
    };
    // The initial window edges are all evaluated up front, in parallel when an
    // executor is available; the queue is a total order on its tuples, so the
    // pop sequence does not depend on push order.
    let mut initial_edges: Vec<(usize, usize)> = Vec::new();
    for (position, &first) in order.iter().enumerate() {
        for &other in order.iter().skip(position + 1).take(CANDIDATE_WINDOW) {
            initial_edges.push((first, other));
        }
    }
    let initial_costs = map_in_order(executor, initial_edges.len(), |i| {
        let &(a, b) = initial_edges.get(i)?;
        let (Some(ca), Some(cb)) = (clusters.get(a), clusters.get(b)) else {
            return None;
        };
        Some(best_config_merged(ca, cb, candidates))
    });
    #[allow(
        clippy::cast_possible_truncation,
        reason = "savings are bounded by total census bits, far inside i64 scaled by 256"
    )]
    for (&(a, b), merged) in initial_edges.iter().zip(initial_costs) {
        let (Some((merged_cost, merged_config)), Some(ca), Some(cb)) =
            (merged, clusters.get(a), clusters.get(b))
        else {
            continue;
        };
        let saving = ca.cost + cb.cost + CLUSTER_OVERHEAD_BITS - merged_cost;
        if saving > 0.0 {
            queue.push(MergeEdge {
                saving_key: (saving * 256.0) as i64,
                a,
                b,
                gen_a: ca.generation,
                gen_b: cb.generation,
                merged_cost,
                merged_config,
            });
        }
    }

    // Step 3: merge while a merge saves bits. Each accepted merge empties one
    // cluster, so the loop runs at most `n - 1` times; stale entries are
    // dropped by their generation stamps.
    let mut live = clusters.len();
    while let Some(edge) = queue.pop() {
        let (a, b, gen_a, gen_b) = (edge.a, edge.b, edge.gen_a, edge.gen_b);
        let (Some(ca), Some(cb)) = (clusters.get(a), clusters.get(b)) else {
            continue;
        };
        if ca.generation != gen_a || cb.generation != gen_b || ca.contexts.is_empty() {
            continue;
        }
        let (merged_cost, merged_config) = (edge.merged_cost, edge.merged_config);
        // Merge b into a.
        let old_fp_a = ca.fp;
        let old_fp_b = cb.fp;
        let new_fp_stats = ca.fp_stats.add(cb.fp_stats);
        let new_fp_a = new_fp_stats.fingerprint();
        let merged_values = if ca.cached.is_some() && cb.cached.is_some() {
            None
        } else {
            Some(merge_values(&ca.values, &cb.values))
        };
        live_set.remove(&(old_fp_a, a));
        live_set.remove(&(old_fp_b, b));
        let (mut moved, moved_cached) = clusters
            .get_mut(b)
            .map(|cb| {
                let contexts = core::mem::take(&mut cb.contexts);
                cb.values.clear();
                let cached = cb.cached.take();
                cb.generation += 1;
                (contexts, cached)
            })
            .unwrap_or_default();
        for &ctx in &moved {
            if let Some(slot) = context_cluster.get_mut(ctx) {
                *slot = Some(a);
            }
        }
        if let Some(ca) = clusters.get_mut(a) {
            ca.contexts.append(&mut moved);
            ca.contexts.sort_unstable();
            if let (Some(dst), Some(src)) = (&mut ca.cached, &moved_cached) {
                for (d, s) in dst.iter_mut().zip(src) {
                    d.merge_from(s);
                }
            } else {
                ca.cached = None;
                ca.values = merged_values.unwrap_or_default();
            }
            ca.cost = merged_cost;
            ca.config = merged_config;
            ca.fp_stats = new_fp_stats;
            ca.fp = new_fp_a;
            ca.generation += 1;
        }
        live_set.insert((new_fp_a, a));
        live -= 1;
        // New candidates for the merged cluster against its LIVE window sorted
        // by updated fingerprint in O(log N + CANDIDATE_WINDOW), preventing
        // tombstone starvation without re-fingerprinting or re-sorting.
        let key = (new_fp_a, a);
        let mut pred_count = 0usize;
        for &(_, other) in live_set
            .range((std::ops::Bound::Unbounded, std::ops::Bound::Excluded(key)))
            .rev()
            .take(CANDIDATE_WINDOW / 2)
        {
            push_edge(&mut queue, &clusters, a, other);
            pred_count += 1;
        }
        for &(_, other) in live_set
            .range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded))
            .take(CANDIDATE_WINDOW.saturating_sub(pred_count))
        {
            push_edge(&mut queue, &clusters, a, other);
        }
    }

    // Step 4: C.2.2's ceiling. Positive-saving merges are exhausted, so any
    // remaining excess is folded by the least-costly merges among fingerprint
    // neighbours regardless of sign (rare: > 255 genuinely distinct distributions).
    // A fold only changes one survivor and the adjacencies around removal
    // and reinsertion. Keep one loss per left endpoint. The right id alone
    // isn't enough: either endpoint can absorb a cluster and keep its place.
    // Still scan in fingerprint order, including the original strict tie rule.
    let mut losses = if live > MAX_CLUSTERS {
        vec![None; clusters.len()]
    } else {
        Vec::new()
    };
    while live > MAX_CLUSTERS {
        let mut best: Option<(f64, usize, usize)> = None;
        let mut prev: Option<usize> = None;
        for &(_, b) in &live_set {
            if let Some(a) = prev
                && let (Some(ca), Some(cb)) = (clusters.get(a), clusters.get(b))
            {
                let key = (ca.generation, b, cb.generation);
                let loss = match losses.get(a).copied().flatten() {
                    Some((previous, loss)) if previous == key => loss,
                    _ => {
                        let (merged_cost, _) = best_config_merged(ca, cb, candidates);
                        let loss = merged_cost - ca.cost - cb.cost;
                        if let Some(slot) = losses.get_mut(a) {
                            *slot = Some((key, loss));
                        }
                        loss
                    }
                };
                if best.is_none_or(|(l, _, _)| loss < l) {
                    best = Some((loss, a, b));
                }
            }
            prev = Some(b);
        }
        let Some((_, a, b)) = best else { break };
        let (old_fp_a, old_fp_b, new_fp_stats, merged_cost, merged_config, merged_values) = {
            let (Some(ca), Some(cb)) = (clusters.get(a), clusters.get(b)) else {
                break;
            };
            let (mc, mcfg) = best_config_merged(ca, cb, candidates);
            let mv = if ca.cached.is_some() && cb.cached.is_some() {
                None
            } else {
                Some(merge_values(&ca.values, &cb.values))
            };
            (ca.fp, cb.fp, ca.fp_stats.add(cb.fp_stats), mc, mcfg, mv)
        };
        let new_fp_a = new_fp_stats.fingerprint();
        live_set.remove(&(old_fp_a, a));
        live_set.remove(&(old_fp_b, b));
        let (mut moved, moved_cached) = clusters
            .get_mut(b)
            .map(|cb| {
                let contexts = core::mem::take(&mut cb.contexts);
                cb.values.clear();
                let cached = cb.cached.take();
                (contexts, cached)
            })
            .unwrap_or_default();
        for &ctx in &moved {
            if let Some(slot) = context_cluster.get_mut(ctx) {
                *slot = Some(a);
            }
        }
        if let Some(ca) = clusters.get_mut(a) {
            ca.contexts.append(&mut moved);
            ca.contexts.sort_unstable();
            if let (Some(dst), Some(src)) = (&mut ca.cached, &moved_cached) {
                for (d, s) in dst.iter_mut().zip(src) {
                    d.merge_from(s);
                }
            } else {
                ca.cached = None;
                ca.values = merged_values.unwrap_or_default();
            }
            ca.cost = merged_cost;
            ca.config = merged_config;
            ca.fp_stats = new_fp_stats;
            ca.fp = new_fp_a;
            ca.generation += 1;
        }
        live_set.insert((new_fp_a, a));
        live -= 1;
    }

    // Step 5: the model. Clusters are numbered in first-context order so the
    // map starts at 0 and stays runs-friendly; dead pre-contexts inherit the
    // previous entry's cluster, which costs nothing beyond the run.
    let mut number_of: Vec<Option<u8>> = vec![None; clusters.len()];
    let mut histograms = Vec::new();
    let mut hybrid_uint = Vec::new();
    let mut context_map = Vec::with_capacity(census.len());
    let mut previous = ClusterId::new(0);
    for slot in &context_cluster {
        let id = match slot {
            None => previous,
            Some(cluster_index) => {
                let number = match number_of.get(*cluster_index).copied().flatten() {
                    Some(number) => number,
                    None => {
                        let number = u8::try_from(histograms.len()).unwrap_or(u8::MAX);
                        if let Some(slot) = number_of.get_mut(*cluster_index) {
                            *slot = Some(number);
                        }
                        let cluster = clusters.get(*cluster_index);
                        let (config, histogram) = if polish_final_configs
                            && let Some(c) = cluster
                            && !c.contexts.is_empty()
                        {
                            let mut dense = [0u64; 2048];
                            let mut overflow = std::collections::BTreeMap::<u32, u64>::new();
                            for &ctx in &c.contexts {
                                if let Some(h) =
                                    census.histogram(jpxl_encode::vardct::ids::PreContextId::new(
                                        u32::try_from(ctx).unwrap_or(u32::MAX),
                                    ))
                                {
                                    for (v, cnt) in h.iter() {
                                        if let Ok(idx) = usize::try_from(v)
                                            && let Some(slot) = dense.get_mut(idx)
                                        {
                                            *slot = slot.saturating_add(u64::from(cnt));
                                        } else {
                                            let slot = overflow.entry(v).or_default();
                                            *slot = slot.saturating_add(u64::from(cnt));
                                        }
                                    }
                                }
                            }
                            let mut raw = Vec::with_capacity(128 + overflow.len());
                            for (idx, &cnt) in dense.iter().enumerate() {
                                if cnt != 0
                                    && let Ok(v) = u32::try_from(idx)
                                {
                                    raw.push((v, cnt));
                                }
                            }
                            raw.extend(overflow);
                            let (_, best_cfg) = best_config_with(&raw, CANDIDATE_CONFIGS);
                            (best_cfg, token_histogram(&raw, best_cfg)?)
                        } else {
                            let config = cluster.map_or((4, 2, 0), |c| c.config);
                            let histogram =
                                match cluster.and_then(|c| c.cached.as_ref()).and_then(|cached| {
                                    candidates
                                        .iter()
                                        .position(|&cand| cand == config)
                                        .and_then(|idx| cached.get(idx))
                                }) {
                                    Some(cached) => histogram_from_cached(cached)?,
                                    None => {
                                        let values = cluster
                                            .map(|c| c.values.as_slice())
                                            .unwrap_or(&[(0, 1)]);
                                        token_histogram(values, config)?
                                    }
                                };
                            (config, histogram)
                        };
                        histograms.push(histogram);
                        #[allow(
                            clippy::cast_possible_truncation,
                            reason = "C.2.3 bounds every field below 16"
                        )]
                        hybrid_uint.push(HybridUintPlan {
                            split_exponent: config.0 as u8,
                            msb_in_token: config.1 as u8,
                            lsb_in_token: config.2 as u8,
                        });
                        number
                    }
                };
                ClusterId::new(number)
            }
        };
        context_map.push(id);
        previous = id;
    }
    if histograms.is_empty() {
        histograms.push(HistogramPlan::new(vec![1u32])?);
        hybrid_uint.push(HybridUintPlan {
            split_exponent: 4,
            msb_in_token: 2,
            lsb_in_token: 0,
        });
    }

    Ok(TrainedModel {
        context_map,
        histograms,
        hybrid_uint,
    })
}

/// Converts cached token counts into a wire [`HistogramPlan`], matching
/// [`token_histogram`]'s empty-histogram fallback and `u32` saturation.
fn histogram_from_cached(cached: &CachedTokens) -> PlanResult<HistogramPlan> {
    let mut counts: Vec<u32> = cached
        .counts
        .iter()
        .map(|&c| u32::try_from(c).unwrap_or(u32::MAX))
        .collect();
    if counts.is_empty() || counts.iter().all(|&c| c == 0) {
        counts = vec![1];
    }
    HistogramPlan::new(counts)
}

/// Token counts of `values` under `config`, as a dense histogram.
fn token_histogram(values: &[(u32, u64)], config: (u32, u32, u32)) -> PlanResult<HistogramPlan> {
    let mut counts: Vec<u32> = vec![0];
    if let Ok(config) = HybridUintConfig::new(config.0, config.1, config.2) {
        for &(value, count) in values {
            let Ok(split) = config.tokenize(value) else {
                continue;
            };
            let index = usize::try_from(split.token).unwrap_or(usize::MAX);
            if index >= counts.len() {
                counts.resize(index + 1, 0);
            }
            if let Some(slot) = counts.get_mut(index) {
                *slot = slot.saturating_add(u32::try_from(count).unwrap_or(u32::MAX));
            }
        }
    }
    if counts.iter().all(|&c| c == 0) {
        counts = vec![1];
    }
    HistogramPlan::new(counts)
}

/// The fewest coded (non-LLF) coefficient positions an `(Order ID, channel)`
/// pair must have seen before a custom order is proposed for it: below this,
/// the F.3.2 stream costs more than any resequencing can save.
const MIN_ORDER_SAMPLES: u64 = 512;

/// §9.4's candidate coefficient orders, from the quantized IR's own
/// per-position nonzero frequencies.
///
/// For every `(Order ID, channel)` the frame uses, the non-LLF tail of the
/// natural order is stably re-sorted by descending nonzero frequency: runs of
/// trailing zeros are what I.4's `non_zeros` countdown ends early on, so
/// front-loading the positions that actually carry mass shortens every
/// varblock's coded suffix. The LLF prefix (`skip = size / 64`) is never
/// touched — F.3.2 cannot express it and I.4 never codes it. §9.4 warns that
/// frequency sorting is a *candidate generator*, not the answer: the caller
/// re-censuses under the candidate and adopts it only on an exact price win.
pub(crate) fn candidate_orders(
    spatial: &SpatialPlan,
    quantized: &QuantizedFrameIr,
) -> PlanResult<OrderSet> {
    // counts[order_id][channel][position] over non-LLF positions.
    let mut counts: Vec<[Vec<u64>; 3]> = (0..NUM_ORDER_IDS)
        .map(|order_id| {
            let cells = order_id_dims(order_id).map_or(0, |(w, h)| w * h);
            core::array::from_fn(|_| vec![0u64; cells])
        })
        .collect();
    let mut totals: Vec<u64> = vec![0; NUM_ORDER_IDS];

    for (group, coefficients) in spatial.lf_groups.iter().zip(quantized.lf_groups.iter()) {
        for (vb, coeff) in group.blocks.iter().zip(coefficients.coefficients.iter()) {
            let order_id = vb.transform.order_id();
            // Phase 30: this ran once per varblock; `natural_coeff_order_ref`
            // borrows the shared per-Order-ID cache instead of cloning it.
            let Some(natural) =
                order_id_dims(order_id).and_then(|(w, h)| natural_coeff_order_ref(w, h))
            else {
                continue;
            };
            let skip = natural.len() / 64;
            if let Some(total) = totals.get_mut(order_id) {
                *total += u64::try_from(natural.len() - skip).unwrap_or(0);
            }
            for channel in 0..3usize {
                let Some(values) = coeff.channel_coeffs(channel) else {
                    continue;
                };
                let Some(slots) = counts.get_mut(order_id).and_then(|c| c.get_mut(channel)) else {
                    continue;
                };
                for (position, &cell) in natural.iter().enumerate().skip(skip) {
                    let nonzero = values
                        .get(usize::try_from(cell).unwrap_or(usize::MAX))
                        .unwrap_or(0)
                        != 0;
                    if nonzero && let Some(slot) = slots.get_mut(position) {
                        *slot += 1;
                    }
                }
            }
        }
    }

    let mut orders = OrderSet::natural();
    for order_id in 0..NUM_ORDER_IDS {
        if totals.get(order_id).copied().unwrap_or(0) < MIN_ORDER_SAMPLES {
            continue;
        }
        let Some(natural) =
            order_id_dims(order_id).and_then(|(w, h)| natural_coeff_order_ref(w, h))
        else {
            continue;
        };
        let skip = natural.len() / 64;
        for channel in 0..3u8 {
            let Some(slots) = counts
                .get(order_id)
                .and_then(|c| c.get(usize::from(channel)))
            else {
                continue;
            };
            // Stable sort keeps the natural sequence among equal frequencies,
            // so an all-equal channel produces the identity and is skipped.
            let mut positions: Vec<usize> = (skip..natural.len()).collect();
            positions.sort_by_key(|&p| core::cmp::Reverse(slots.get(p).copied().unwrap_or(0)));
            if positions.iter().enumerate().all(|(i, &p)| p == skip + i) {
                continue;
            }
            // Per-(order_id, channel) net-gain gate: a custom permutation must
            // pull enough nonzero mass toward the front to plausibly amortise
            // its Lehmer F.3.2 header entries, avoiding bundle pollution when
            // one channel wins and another loses.
            let non_llf = u64::try_from(natural.len() - skip).unwrap_or(0);
            let block_count = totals.get(order_id).copied().unwrap_or(0) / non_llf.max(1);
            let mut natural_rank_mass = 0u64;
            let mut sorted_rank_mass = 0u64;
            let mut moved_entries = 0u64;
            for (rank, &orig_pos) in positions.iter().enumerate() {
                let c = slots.get(orig_pos).copied().unwrap_or(0);
                let orig_rel = u64::try_from(orig_pos.saturating_sub(skip)).unwrap_or(0);
                let rank_u64 = u64::try_from(rank).unwrap_or(0);
                natural_rank_mass = natural_rank_mass.saturating_add(c.saturating_mul(orig_rel));
                sorted_rank_mass = sorted_rank_mass.saturating_add(c.saturating_mul(rank_u64));
                if orig_pos != skip + rank {
                    moved_entries += 1;
                }
            }
            let est_header_bits = moved_entries.saturating_mul(3).saturating_add(16);
            let rank_gain = natural_rank_mass.saturating_sub(sorted_rank_mass);
            if block_count == 0 || rank_gain < est_header_bits {
                continue;
            }
            let mut table: Vec<u32> = natural.get(..skip).unwrap_or_default().to_vec();
            table.extend(positions.iter().filter_map(|&p| natural.get(p).copied()));
            orders = orders.with_order(
                OrderId::new(u8::try_from(order_id).unwrap_or(0)),
                channel,
                table,
            )?;
        }
    }
    Ok(orders)
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "test-only assertions over models this module just built"
)]
mod tests {
    use super::*;
    use jpxl_encode::vardct::ids::PreContextId;

    fn census_with(populations: &[&[(u32, u32)]]) -> CensusSink {
        let mut census = CensusSink::new(populations.len());
        for (context, values) in populations.iter().enumerate() {
            for &(value, count) in *values {
                for _ in 0..count {
                    census_add(&mut census, context, value);
                }
            }
        }
        census
    }

    fn census_add(census: &mut CensusSink, context: usize, value: u32) {
        use jpxl_encode::vardct::HfEventSink;
        census.coefficient(
            PreContextId::new(u32::try_from(context).unwrap_or(u32::MAX)),
            value,
        );
    }

    #[test]
    fn identical_contexts_merge_and_different_ones_stay_apart() {
        let zeros: &[(u32, u32)] = &[(0, 900), (1, 40), (2, 10)];
        let heavy: &[(u32, u32)] = &[(30, 200), (60, 200), (120, 200)];
        let model = train(&census_with(&[zeros, zeros, heavy, zeros, heavy])).expect("trains");
        // The three zero-heavy contexts share one cluster, the two heavy ones
        // another.
        assert_eq!(model.histograms.len(), 2);
        assert_eq!(model.context_map[0], model.context_map[1]);
        assert_eq!(model.context_map[0], model.context_map[3]);
        assert_eq!(model.context_map[2], model.context_map[4]);
        assert_ne!(model.context_map[0], model.context_map[2]);
    }

    #[test]
    fn the_chosen_config_never_models_worse_than_the_legacy_one() {
        // The invariant the candidate list guarantees by construction, stated
        // as a test so a candidate-list edit cannot silently drop the legacy
        // configuration: whatever the population, the trainer's choice prices
        // at or below slice 12's frame-wide (4, 2, 0).
        for values in [
            vec![(0u32, 1000u64), (1, 20)],
            vec![(200, 300), (900, 300), (3000, 300)],
            vec![(0, 10), (1, 10), (2, 10), (3, 10), (31, 10)],
            vec![(65_000, 5)],
        ] {
            let (best_cost, config) = best_config(&values);
            let legacy = data_cost(&values, (4, 2, 0)).expect("legacy prices");
            assert!(
                best_cost <= legacy,
                "config {config:?} at {best_cost:.1} bits must not lose to \
                 the legacy (4, 2, 0) at {legacy:.1} bits for {values:?}"
            );
        }
    }

    #[cfg(feature = "g5-bounded-entropy")]
    #[test]
    fn bounded_ranker_keeps_legacy_and_at_most_one_alternative() {
        let census = census_with(&[
            &[(0, 1000), (1, 100), (64, 20), (4096, 4)],
            &[(0, 500), (7, 80), (511, 12)],
        ]);
        let candidates = bounded_candidate_configs(&census);
        assert!(!candidates.is_empty());
        assert!(candidates.len() <= BOUNDED_CONFIGS);
        assert_eq!(candidates[0], FAST_CANDIDATE_CONFIGS[0]);
        if let Some(alternative) = candidates.get(1) {
            assert_ne!(*alternative, FAST_CANDIDATE_CONFIGS[0]);
        }
    }

    #[test]
    fn dead_contexts_inherit_their_neighbour_and_the_model_stays_legal() {
        let mut census = CensusSink::new(6);
        census_add(&mut census, 1, 0);
        census_add(&mut census, 1, 0);
        census_add(&mut census, 4, 7);
        let model = train(&census).expect("trains");
        assert_eq!(model.context_map.len(), 6);
        assert_eq!(model.histograms.len(), model.hybrid_uint.len());
        for id in &model.context_map {
            assert!(usize::from(id.get()) < model.histograms.len());
        }
    }

    #[test]
    fn densify_inplace_is_dense() {
        let mut map = vec![4u8, 0, 4, 9, 0, 9];
        densify_inplace(&mut map);
        assert_eq!(map, vec![1, 0, 1, 2, 0, 2]);
        let max = map.iter().copied().max().unwrap_or(0);
        assert!(max < 16, "densified labels must stay under I.2.2's ceiling");
    }

    #[test]
    fn the_merge_loop_is_bounded_and_respects_the_cluster_ceiling() {
        // 300 deliberately incompatible distributions: values far apart, so
        // positive-saving merges are rare and the ceiling logic runs.
        let populations: Vec<Vec<(u32, u32)>> = (0..300u32)
            .map(|i| vec![(i * 97, 50), (i * 97 + 13, 25)])
            .collect();
        let refs: Vec<&[(u32, u32)]> = populations.iter().map(Vec::as_slice).collect();
        let model = train(&census_with(&refs)).expect("trains");
        assert!(
            model.histograms.len() <= MAX_CLUSTERS,
            "C.2.2 ceiling: {} clusters",
            model.histograms.len()
        );
    }

    #[test]
    fn token_prices_match_direct_splits_including_the_uncached_tail() {
        assert_eq!(cost_tables().len(), CANDIDATE_CONFIGS.len());
        for (&candidate, table) in CANDIDATE_CONFIGS.iter().zip(cost_tables()) {
            let (s, m, l) = candidate;
            let config = HybridUintConfig::new(s, m, l).expect("valid candidate");
            assert!(config.max_token(u32::MAX).expect("representable") < 256);
            assert_eq!(table.len(), 2048);
            let values = (0..2049)
                .chain([65535, u32::MAX])
                .map(|v| (v, u64::from(v % 7) + 1))
                .collect::<Vec<_>>();
            let direct = data_cost(&values, candidate).expect("direct price");
            let cached = price_tokens(&values, candidate, table).expect("cached price");
            assert_eq!(cached.to_bits(), direct.to_bits());
        }
    }

    #[test]
    fn cached_tokens_and_fingerprint_stats_match_direct_merge_bit_for_bit() {
        let a: Vec<(u32, u64)> = vec![(0, 120), (1, 45), (2, 19), (5, 7), (17, 3), (3000, 1)];
        let b: Vec<(u32, u64)> = vec![(0, 80), (1, 12), (3, 9), (5, 4), (400, 2), (3000, 5)];
        let merged = merge_values(&a, &b);
        assert_eq!(
            FingerprintStats::from_values(&a)
                .add(FingerprintStats::from_values(&b))
                .fingerprint(),
            fingerprint(&merged)
        );
        for (&candidate, table) in CANDIDATE_CONFIGS.iter().zip(cost_tables()) {
            let ta = CachedTokens::from_values(&a, candidate, table).expect("cached a");
            let tb = CachedTokens::from_values(&b, candidate, table).expect("cached b");
            let cached_cost = CachedTokens::price_merged(&ta, &tb);
            let direct_cost = price_tokens(&merged, candidate, table).expect("direct merged");
            assert_eq!(cached_cost.to_bits(), direct_cost.to_bits());
            let mut combined = ta.clone();
            combined.merge_from(&tb);
            let from_merged =
                CachedTokens::from_values(&merged, candidate, table).expect("cached merged");
            assert_eq!(combined.counts, from_merged.counts);
            assert_eq!(combined.total, from_merged.total);
            assert_eq!(combined.raw_bits.to_bits(), from_merged.raw_bits.to_bits());
        }
    }

    #[test]
    fn forced_folds_match_the_uncached_context_map() {
        // Every pair uses different tokens with the Fast configuration.
        // The counts make even a one-token mismatch too costly to merge
        // voluntarily. The forced folds include many equal-loss neighbours.
        let value = |t: u32| match t {
            0..=15 => t,
            16..=19 => 16 + (t - 16) * 4,
            20..=23 => 32 + (t - 20) * 8,
            _ => 64,
        };
        let populations: Vec<_> = (0..24u32)
            .flat_map(|a| (a + 1..25).map(move |b| [(value(a), 800), (value(b), 800)]))
            .collect();
        let refs: Vec<_> = populations.iter().map(<[_; 2]>::as_slice).collect();
        let model = train_with_configs(&census_with(&refs), FAST_CANDIDATE_CONFIGS, None, false)
            .expect("trains");
        assert_eq!(model.histograms.len(), MAX_CLUSTERS);
        let mut seen = std::collections::BTreeMap::new();
        let mut folds = Vec::new();
        for (i, id) in model.context_map.iter().enumerate() {
            let first = *seen.entry(id.get()).or_insert(i);
            if i != first {
                folds.push((first, i));
            }
        }
        // All non-singletons from 0.4's uncached scan. Each pair maps a
        // repeated context to its first occurrence in serialization order.
        assert_eq!(
            folds,
            [
                (20, 21),
                (22, 23),
                (42, 43),
                (44, 45),
                (64, 65),
                (66, 67),
                (85, 86),
                (87, 88),
                (68, 89),
                (105, 106),
                (107, 108),
                (124, 125),
                (126, 127),
                (109, 128),
                (142, 143),
                (144, 145),
                (159, 160),
                (161, 162),
                (146, 163),
                (175, 176),
                (177, 178),
                (190, 191),
                (192, 193),
                (179, 194),
                (204, 205),
                (206, 207),
                (219, 220),
                (208, 221),
                (231, 232),
                (242, 243),
                (233, 244),
                (252, 253),
                (261, 262),
                (254, 263),
                (269, 270),
                (276, 277),
                (271, 278),
                (282, 283),
                (287, 288),
                (284, 289),
                (291, 292),
                (294, 295),
                (293, 296),
                (294, 297),
                (298, 299),
            ]
        );
    }

    #[test]
    fn btree_clustering_is_deterministic_across_thread_counts() {
        // 320 contexts spanning both merge-friendly groups and >MAX_CLUSTERS
        // distinct shapes so both Step 3 and Step 4 are exercised.
        let populations: Vec<Vec<(u32, u32)>> = (0..320u32)
            .map(|i| {
                let bucket = i % 80;
                vec![(0, 10 + (i % 7) * 5), (1 + bucket * 3, 20), (2 + i * 2, 12)]
            })
            .collect();
        let refs: Vec<&[(u32, u32)]> = populations.iter().map(Vec::as_slice).collect();
        let census = census_with(&refs);
        let serial_exec = jpxl_encode::EncodeResources::serial().executor();
        let parallel_exec = jpxl_encode::EncodeResources::groups(4).executor();

        let serial = train_with_executor(&census, Some(&serial_exec)).expect("serial");
        let parallel = train_with_executor(&census, Some(&parallel_exec)).expect("parallel");
        assert_eq!(serial.context_map, parallel.context_map);
        assert_eq!(serial.hybrid_uint, parallel.hybrid_uint);
        assert_eq!(serial.histograms, parallel.histograms);
        assert!(serial.histograms.len() <= MAX_CLUSTERS);
    }
}
