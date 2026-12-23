//! Deterministic, compact prices for an already-trained HF entropy model.
//!
//! This is a ranking view, not a second entropy encoder. It consumes the
//! canonical I.4 event walk and prices each hybrid-uint token plus its extra
//! bits from the finalist's own histogram counts. The exact writer remains
//! the admission gate for every changed plan.

use jpxl_encode::vardct::HfEventSink;
use jpxl_encode::vardct::ids::PreContextId;
use jpxl_encode::vardct::plan::EntropyModelPlan;

use crate::{PolicyError, Result};

const COST_FRAC_BITS: u32 = 8;
const COST_ONE: u32 = 1 << COST_FRAC_BITS;
/// ANS minimum floor (`LOG_TAB_SIZE = 12` -> `p = 1/4096` -> `12` bits) plus a
/// 2-bit unseen-alphabet header margin when pricing a zero-count bin.
const UNSEEN_FLOOR_Q8: u32 = 12 * COST_ONE;
const UNSEEN_PENALTY_Q8: u32 = 2 * COST_ONE;

const SMALL_VALUE_LUT_LEN: usize = 32;

#[derive(Debug, Clone)]
struct ClusterCost {
    total_log2_q8: u32,
    /// `Some(log2_q8(count))` when `count > 0`, `None` for zero-count bins.
    count_log2_q8: Box<[Option<u32>]>,
    hybrid: jpxl_entropy::HybridUintConfig,
    /// Precomputed bit costs in `f32` for packed values `0..32` (`|q| <= 16`)
    /// so the inner empirical §I.4 trellis DP pays a single L1 table lookup.
    small_bits: [f32; SMALL_VALUE_LUT_LEN],
}

/// A fixed-point pricing view of one trained HF entropy model.
///
/// Costs use Q8 bits. Construction performs all logarithms with integer
/// arithmetic, so ranking is stable across platforms and libm versions.
#[derive(Debug, Clone)]
pub struct EntropyCostView {
    context_map: Box<[usize]>,
    clusters: Box<[ClusterCost]>,
}

impl EntropyCostView {
    /// Builds a view over `model`'s context map, histograms and hybrid configs.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::Unsupported`] when the trained plan is internally
    /// inconsistent. Validation normally catches those shapes first.
    pub fn from_model(model: &EntropyModelPlan) -> Result<Self> {
        if model.histograms.len() != model.hybrid_uint.len() {
            return Err(PolicyError::Unsupported {
                what: "an entropy model with mismatched histograms and hybrid configs",
            });
        }
        let mut clusters = Vec::with_capacity(model.histograms.len());
        for (histogram, hybrid) in model.histograms.iter().zip(model.hybrid_uint.iter()) {
            let total = histogram
                .counts()
                .iter()
                .fold(0u64, |sum, &count| sum.saturating_add(u64::from(count)))
                .max(1);
            let hybrid = jpxl_entropy::HybridUintConfig::new(
                u32::from(hybrid.split_exponent),
                u32::from(hybrid.msb_in_token),
                u32::from(hybrid.lsb_in_token),
            )
            .map_err(|_| PolicyError::Unsupported {
                what: "an invalid trained hybrid-uint configuration",
            })?;
            let total_log2_q8 = log2_q8(total);
            let count_log2_q8: Box<[Option<u32>]> = histogram
                .counts()
                .iter()
                .map(|&count| (count > 0).then(|| log2_q8(u64::from(count))))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let mut small_bits = [0.0f32; SMALL_VALUE_LUT_LEN];
            for (v, slot) in small_bits.iter_mut().enumerate() {
                let q8 = if let Ok(split) = hybrid.tokenize(u32::try_from(v).unwrap_or(0)) {
                    let token = usize::try_from(split.token).unwrap_or(usize::MAX);
                    let tok_q8 = match count_log2_q8.get(token).copied().flatten() {
                        Some(cl2) => total_log2_q8.saturating_sub(cl2),
                        None => total_log2_q8
                            .max(UNSEEN_FLOOR_Q8)
                            .saturating_add(UNSEEN_PENALTY_Q8),
                    };
                    tok_q8.saturating_add(split.extra_bits.saturating_mul(COST_ONE))
                } else {
                    total_log2_q8
                        .max(UNSEEN_FLOOR_Q8)
                        .saturating_add(UNSEEN_PENALTY_Q8)
                };
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "Q8 bit costs are well below 2^20; exact in f32"
                )]
                let bits = q8 as f32 * (1.0 / 256.0);
                *slot = bits;
            }
            clusters.push(ClusterCost {
                total_log2_q8,
                count_log2_q8,
                hybrid,
                small_bits,
            });
        }
        let context_map = model
            .context_map
            .iter()
            .map(|cluster| usize::from(cluster.get()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        if context_map.iter().any(|&cluster| cluster >= clusters.len()) {
            return Err(PolicyError::Unsupported {
                what: "an entropy context mapped outside its trained clusters",
            });
        }
        Ok(Self {
            context_map,
            clusters: clusters.into_boxed_slice(),
        })
    }

    /// Prices one raw I.4 value in Q8 bits.
    pub fn cost_q8(&self, context: PreContextId, value: u32) -> Result<u32> {
        let context = usize::try_from(context.get()).unwrap_or(usize::MAX);
        let cluster_index =
            self.context_map
                .get(context)
                .copied()
                .ok_or(PolicyError::Unsupported {
                    what: "an HF event context outside the entropy cost view",
                })?;
        let cluster = self
            .clusters
            .get(cluster_index)
            .ok_or(PolicyError::Unsupported {
                what: "an HF event cluster outside the entropy cost view",
            })?;
        let split = cluster
            .hybrid
            .tokenize(value)
            .map_err(|_| PolicyError::Unsupported {
                what: "an HF event value outside its hybrid-uint configuration",
            })?;
        let token = usize::try_from(split.token).unwrap_or(usize::MAX);
        let token_bits_q8 = match cluster.count_log2_q8.get(token).copied().flatten() {
            Some(count_log2) => cluster.total_log2_q8.saturating_sub(count_log2),
            None => cluster
                .total_log2_q8
                .max(UNSEEN_FLOOR_Q8)
                .saturating_add(UNSEEN_PENALTY_Q8),
        };
        Ok(token_bits_q8.saturating_add(split.extra_bits.saturating_mul(COST_ONE)))
    }

    /// Fast `f32` bit-cost lookup for empirical §I.4 trellis DP.
    ///
    /// Uses the L1-resident `small_bits` table for packed values `< 32`
    /// (`|q| <= 16`) and falls back to exact `cost_q8` for larger values.
    #[must_use]
    #[inline]
    pub fn cost_bits_f32(&self, context: u64, value: u32) -> f32 {
        let Some(&cluster_index) = usize::try_from(context)
            .ok()
            .and_then(|c| self.context_map.get(c))
        else {
            return 14.0;
        };
        let Some(cluster) = self.clusters.get(cluster_index) else {
            return 14.0;
        };
        if let Some(&bits) = cluster.small_bits.get(value as usize) {
            return bits;
        }
        let q8 = u32::try_from(context)
            .ok()
            .and_then(|c| self.cost_q8(PreContextId::new(c), value).ok())
            .unwrap_or(UNSEEN_FLOOR_Q8 + UNSEEN_PENALTY_Q8);
        #[allow(
            clippy::cast_precision_loss,
            reason = "Q8 bit costs are well below 2^20; exact in f32"
        )]
        {
            q8 as f32 * (1.0 / 256.0)
        }
    }
}

/// A canonical-walk sink that totals [`EntropyCostView`] prices.
pub struct EntropyCostSink<'a> {
    view: &'a EntropyCostView,
    total_q8: u64,
    error: Option<PolicyError>,
}

impl<'a> EntropyCostSink<'a> {
    /// Starts an empty total.
    #[must_use]
    pub const fn new(view: &'a EntropyCostView) -> Self {
        Self {
            view,
            total_q8: 0,
            error: None,
        }
    }

    fn record(&mut self, context: PreContextId, value: u32) {
        if self.error.is_some() {
            return;
        }
        match self.view.cost_q8(context, value) {
            Ok(cost) => self.total_q8 = self.total_q8.saturating_add(u64::from(cost)),
            Err(error) => self.error = Some(error),
        }
    }

    /// Returns the accumulated Q8-bit total.
    pub fn finish(self) -> Result<u64> {
        self.error.map_or(Ok(self.total_q8), Err)
    }
}

impl HfEventSink for EntropyCostSink<'_> {
    fn nonzeros(&mut self, context: PreContextId, value: u32) {
        self.record(context, value);
    }

    fn coefficient(&mut self, context: PreContextId, value: u32) {
        self.record(context, value);
    }
}

/// `floor(log2(value) * 256)`, using only integer arithmetic.
fn log2_q8(value: u64) -> u32 {
    debug_assert!(value > 0);
    let integer = value.ilog2();
    let mut normalized = u128::from(value) << (63 - integer);
    let mut fraction = 0u32;
    for bit in (0..COST_FRAC_BITS).rev() {
        normalized = normalized.saturating_mul(normalized) >> 63;
        if normalized >= (1u128 << 64) {
            normalized >>= 1;
            fraction |= 1 << bit;
        }
    }
    integer.saturating_mul(COST_ONE).saturating_add(fraction)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpxl_encode::vardct::ids::ClusterId;
    use jpxl_encode::vardct::plan::{HistogramPlan, HybridUintPlan};

    fn model(counts: Vec<u32>) -> EntropyModelPlan {
        EntropyModelPlan {
            context_map: vec![ClusterId::new(0)].into_boxed_slice(),
            histograms: vec![HistogramPlan::new(counts).expect("counts")].into_boxed_slice(),
            hybrid_uint: vec![HybridUintPlan::default()].into_boxed_slice(),
        }
    }

    #[test]
    fn integer_log2_q8_is_exact_at_powers_of_two() {
        for power in 0..=32 {
            assert_eq!(log2_q8(1u64 << power), power * COST_ONE);
        }
    }

    #[test]
    fn common_symbols_cost_less_and_extra_bits_are_charged() {
        let view = EntropyCostView::from_model(&model(vec![64, 16, 4, 1])).expect("view");
        let ctx = PreContextId::new(0);
        assert!(view.cost_q8(ctx, 0).expect("zero") < view.cost_q8(ctx, 1).expect("one"));
        assert!(view.cost_q8(ctx, 1).expect("one") < view.cost_q8(ctx, 3).expect("three"));
        assert!(view.cost_q8(ctx, 8).expect("eight") > view.cost_q8(ctx, 3).expect("three"));
    }

    #[test]
    fn invalid_model_shapes_are_rejected() {
        let mut broken = model(vec![1]);
        broken.hybrid_uint = Box::new([]);
        assert!(EntropyCostView::from_model(&broken).is_err());
    }

    #[test]
    fn zero_count_and_out_of_range_bins_cost_ans_floor_rather_than_count_one() {
        let mut m = model(vec![64, 0, 1]);
        m.hybrid_uint = vec![HybridUintPlan {
            split_exponent: 4,
            msb_in_token: 0,
            lsb_in_token: 0,
        }]
        .into_boxed_slice();
        let view = EntropyCostView::from_model(&m).expect("view");
        let ctx = PreContextId::new(0);
        let seen_one = view.cost_q8(ctx, 2).expect("count=1");
        let unseen_zero = view.cost_q8(ctx, 1).expect("count=0");
        let unseen_oob = view.cost_q8(ctx, 5).expect("out-of-range");
        assert!(
            unseen_zero > seen_one,
            "zero-count bin ({unseen_zero}) must cost strictly more than count=1 ({seen_one})"
        );
        assert_eq!(unseen_zero, unseen_oob);
    }
}
