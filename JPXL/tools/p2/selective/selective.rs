//! A frozen development experiment. No clock readings or live feedback.
struct Band {
    target: f64,
    // Smoothed corrected hit rates, or zero if the fitting safeguard failed.
    after: [f64; 2],
    errors: [f64; 63],
}

struct Model {
    weights: [f64; 36],
    costs: [f64; 2],
    bands: [Band; 6],
}

include!("frozen.rs");

pub(super) struct Policy {
    model: &'static Model,
    band: &'static Band,
    share: f64,
}

impl Policy {
    pub(super) fn for_target(target: f64, reserve: f64, area: u64) -> Option<Self> {
        // Only the two fixed baseline presets have calibration.
        let model = match reserve {
            0.06 => &FAST,
            0.03 => &BALANCED,
            _ => return None,
        };
        let band = model.bands.iter().find(|b| b.target == target)?;
        let share = model.costs[usize::from(area >= 512 * 512)];
        // Even zero chance of an initial hit cannot justify collecting
        // the block statistics when neither direction can repay a replan.
        band.after.iter().any(|&p| p > share).then_some(Self {
            model,
            band,
            share,
        })
    }

    pub(super) fn estimate(&self, features: &[f64]) -> f64 {
        let (bias, w) = self.model.weights.split_first().expect("intercept");
        assert_eq!(features.len(), w.len());
        bias + features.iter().zip(w).map(|(x, b)| x * b).sum::<f64>()
    }

    pub(super) fn correct(&self, estimate: f64, finer: bool, low: f64, high: f64) -> bool {
        let after = self.band.after[usize::from(finer)];
        let mut hit = 0;
        let mut miss = 0;
        for residual in self.band.errors {
            let value = estimate + residual;
            hit += i32::from((low..=high).contains(&value));
            miss += i32::from(if finer { value > high } else { value < low });
        }
        supported(hit, miss, after, self.share)
    }
}

fn supported(hit: i32, miss: i32, after: f64, share: f64) -> bool {
    // Each fitting target has exactly 63 leave-family-out residuals.
    // A successful skip saves one render and one later plan. Charge the
    // full extra plan now, even if the predicted landing misses.
    4 * miss >= 3 * 63 && after - f64::from(hit) / 63.0 > share
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probable_miss_does_not_pay_for_an_expensive_replan() {
        assert!(supported(8, 51, 0.5, 0.1));
        assert!(!supported(8, 51, 0.5, 0.4));
        assert!(!supported(0, 63, 0.5, 0.5));
    }

    #[test]
    fn cheap_correction_still_requires_directional_confidence() {
        assert!(!supported(1, 47, 0.8, 0.01));
        assert!(supported(1, 48, 0.8, 0.01));
        assert!(!supported(0, 63, 0.0, 0.01));
    }

    #[test]
    fn no_extrapolation_to_an_unmeasured_target_or_preset() {
        assert!(Policy::for_target(86., 0.06, 512 * 512).is_none());
        assert!(Policy::for_target(85., 0.02, 512 * 512).is_none());
    }
}
