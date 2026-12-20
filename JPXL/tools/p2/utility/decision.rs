// Only compiled into the disposable Colab pilot.
include!("parameters.rs");

pub(super) fn worth_collecting(target: f64) -> bool {
    ENABLED.contains(&target)
        || std::env::var_os("P2_AUDIT").is_some()
        || std::env::var_os("P2_UNBUDGETED").is_some()
}

fn acceptable(bytes: f64, score: f64, risk: f64, net: f64) -> bool {
    bytes <= 0.0 && score >= 0.0 && risk <= LIMIT && net > 0.0
}

impl Policy {
    pub(super) fn price(&self, area: u64, f: &[f64], step: f64) -> bool {
        let a = area as f64 / 65536.0;
        let x = [a, f[30], f[31], f[32], step, step.abs(),
                 f[6], f[19], f[22], f[21] + f[23], f[27]];
        let collection = (COST[0] + COST[1] * a).max(0.0);
        let [bytes, score, logit, saved] = COEFFICIENTS.map(|w| {
            w[1..].iter().zip(x).fold(w[0], |y, (k, v)| y + k * v)
        });
        let risk = 1.0 / (1.0 + (-logit).exp());
        let net = saved - collection;
        let supported = step != 0.0 && self.band.after[usize::from(step > 0.0)] > 0.0;
        let take = supported && acceptable(bytes, score, risk, net);
        if std::env::var_os("P2_AUDIT").is_some() {
            // The audit applies all supported moves to label both choices.
            eprintln!("forecast [{bytes},{score},{saved},{collection},{net},{risk},{take},{supported},{step}]");
            eprintln!("inputs {f:?}");
            supported
        } else {
            take
        }
    }
}

#[cfg(test)]
mod utility_tests {
    use super::*;

    #[test]
    fn every_cost_and_quality_check_must_pass() {
        assert!(acceptable(0.0, 0.0, LIMIT, 0.1));
        assert!(!acceptable(0.01, 0.2, 0.0, 1.0));
        assert!(!acceptable(-0.2, -0.1, 0.0, 1.0));
        assert!(!acceptable(-0.2, 0.1, LIMIT + 0.001, 1.0));
        assert!(!acceptable(-0.2, 0.1, 0.0, 0.0));
        assert!(!acceptable(-0.2, 0.1, f64::NAN, 1.0));
    }
}
