"""Unit tests for the pure fitting helpers of quality_predictor_v2.py."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import quality_predictor_v2 as qpv2


class SolveTest(unittest.TestCase):
    def test_solve_linear_recovers_exact_solution(self):
        matrix = [[2.0, 1.0], [1.0, 3.0]]
        rhs = [5.0, 10.0]
        x = qpv2.solve_linear(matrix, rhs)
        self.assertAlmostEqual(x[0], 1.0, places=9)
        self.assertAlmostEqual(x[1], 3.0, places=9)


class OlsTest(unittest.TestCase):
    def test_ols_recovers_a_noiseless_line(self):
        xs = [[float(i)] for i in range(10)]
        ys = [3.0 + 2.0 * i for i in range(10)]
        w = qpv2.fit_ols(xs, ys, [1.0] * 10, ridge=0.0)
        self.assertAlmostEqual(w[0], 3.0, places=6)
        self.assertAlmostEqual(w[1], 2.0, places=6)


class QuantileTest(unittest.TestCase):
    def test_median_fit_splits_asymmetric_noise(self):
        # y = 5 + x with one gross positive outlier; the median fit should
        # stay near the line while OLS is dragged upward.
        xs = [[float(i)] for i in range(20)]
        ys = [5.0 + i for i in range(20)]
        ys[10] += 50.0
        w = qpv2.fit_quantile(xs, ys, [1.0] * 20, tau=0.5)
        predicted = qpv2.predict(w, [10.0])
        self.assertLess(abs(predicted - 15.0), 1.0)

    def test_higher_tau_sits_above_lower_tau(self):
        # Constant-feature rows with spread: quantiles must order.
        xs = [[0.0]] * 50
        ys = [float(i) for i in range(50)]
        w50 = qpv2.fit_quantile(xs, ys, [1.0] * 50, tau=0.5)
        w90 = qpv2.fit_quantile(xs, ys, [1.0] * 50, tau=0.9)
        self.assertGreater(qpv2.predict(w90, [0.0]), qpv2.predict(w50, [0.0]) + 5.0)


class LogisticTest(unittest.TestCase):
    def test_degenerate_single_class_saturates(self):
        w = qpv2.fit_logistic([[0.0]] * 5, [0.0] * 5, [1.0] * 5)
        self.assertLess(w[0], -5.0)
        w = qpv2.fit_logistic([[0.0]] * 5, [1.0] * 5, [1.0] * 5)
        self.assertGreater(w[0], 5.0)

    def test_separable_classes_order_by_feature(self):
        xs = [[-1.0]] * 10 + [[1.0]] * 10
        ys = [0.0] * 10 + [1.0] * 10
        w = qpv2.fit_logistic(xs, ys, [1.0] * 20)
        self.assertGreater(w[1], 0.5)


class StandardizerTest(unittest.TestCase):
    def test_median_and_mad(self):
        rows = [[float(v)] for v in (1, 2, 3, 4, 100)]
        centers, scales = qpv2.robust_standardizer(rows)
        self.assertEqual(centers[0], 3.0)
        # MAD of [2,1,0,1,97] sorted -> 1; scale = 1.4826.
        self.assertAlmostEqual(scales[0], 1.4826, places=4)


class BytesTest(unittest.TestCase):
    ROW = {
        "label_bytes": 1000,
        "neighbor_bytes": [
            {"effective_scale": 500, "bytes": 800},
            {"effective_scale": 1000, "bytes": 1000},
            {"effective_scale": 2000, "bytes": 1300},
        ],
    }

    def test_interpolates_between_priced_points(self):
        ratio = qpv2.simulate_bytes_ratio(self.ROW, 1000.0)
        self.assertAlmostEqual(ratio, 1.0, places=6)
        finer = qpv2.simulate_bytes_ratio(self.ROW, 2000.0)
        self.assertAlmostEqual(finer, 1.3, places=6)

    def test_none_without_enough_pricing(self):
        row = {"label_bytes": 1000, "neighbor_bytes": [{"effective_scale": 1000, "bytes": 1000}]}
        self.assertIsNone(qpv2.simulate_bytes_ratio(row, 1000.0))


class FamilyWeightTest(unittest.TestCase):
    def test_each_family_carries_equal_total_weight(self):
        rows = [
            {"family_id": "a"},
            {"family_id": "a"},
            {"family_id": "b"},
        ]
        weights = qpv2.family_weights(rows)
        self.assertAlmostEqual(weights[0] + weights[1], 1.0)
        self.assertAlmostEqual(weights[2], 1.0)


class GateTest(unittest.TestCase):
    def test_gate_verdicts(self):
        metrics = {
            "median_abs_ln_error": 0.08,
            "p90_abs_ln_error": 0.25,
            "p99_abs_ln_error": 0.5,
            "first_plan_success": 0.9,
            "simulated_byte_geomean": 1.01,
        }
        verdicts = qpv2.gate_verdicts(metrics)
        self.assertTrue(verdicts["quick_screen"]["passed"])
        self.assertTrue(verdicts["production"]["passed"])
        metrics["p90_abs_ln_error"] = 0.5
        verdicts = qpv2.gate_verdicts(metrics)
        self.assertFalse(verdicts["quick_screen"]["passed"])
        self.assertFalse(verdicts["production"]["passed"])


class EndToEndTest(unittest.TestCase):
    def synthetic_rows(self) -> list[dict]:
        # Crossing law: ln(scale) = 6 + 1.5*ln(loss ratio) + 0.8*ln(q50) style —
        # exactly linear in the trainer's feature space, so LOFO must nail it.
        rows = []
        for fam in range(8):
            q50 = 10.0 ** (-6 + fam * 0.4)
            flat = 0.1 * fam / 8.0
            sf = {
                "width": 640,
                "height": 480,
                "grayscale": False,
                "luma_variance_q10": q50 * 0.5,
                "luma_variance_q50": q50,
                "luma_variance_q90": q50 * 2.0,
                "chroma_variance_q50": q50 * 0.7,
                "flat_fraction": flat,
                "edge_proxy": q50,
            }
            for t_idx, target in enumerate(qpv2.TARGET_KNOTS):
                # Linear in ln(loss) — the pooled model's family — plus a
                # deterministic residual spread so the quantile fits have
                # something to separate on.
                y = (
                    6.0
                    - 0.35 * math.log(qpv2.EPS + q50)
                    - 0.9 * (math.log(100.0 - target) - qpv2.X_T_CENTER)
                    + 0.15 * math.sin(2.7 * (fam * 7 + t_idx))
                )
                scale = math.exp(y)
                rows.append(
                    {
                        "image_id": f"img{fam}",
                        "family_id": f"fam{fam}",
                        "split": "calibration",
                        "class": "photo",
                        "target": target,
                        "state": "crossed",
                        "crossing_scale": scale,
                        "label_rung": int(scale),
                        "beta": 0.8,
                        "label_bytes": 1000,
                        "neighbor_bytes": [
                            {"effective_scale": scale / 1.3, "bytes": 900},
                            {"effective_scale": scale, "bytes": 1000},
                            {"effective_scale": scale * 1.3, "bytes": 1100},
                        ],
                        "source_features": sf,
                    }
                )
        return rows

    def test_lofo_recovers_a_linear_law(self):
        rows = self.synthetic_rows()
        metrics = qpv2.evaluate_lofo(rows, "source")
        self.assertIsNotNone(metrics["median_abs_ln_error"])
        # The law is representable; the deterministic +-0.15 spread bounds
        # the median error from above, and the tau=0.9 candidate should
        # clear most of that spread.
        self.assertLess(metrics["median_abs_ln_error"], 0.2)
        self.assertGreaterEqual(metrics["first_plan_success"], 0.75)

    def test_candidate_quantile_sits_above_the_median(self):
        model = qpv2.train_all(self.synthetic_rows(), "source")
        for target, knot in model["knots"].items():
            self.assertGreater(
                knot["candidate"][0],
                knot["median"][0],
                f"tau=0.9 must sit above tau=0.5 at target {target}",
            )


class CaseTableTest(unittest.TestCase):
    """The qpv2-stp/1 case table: structure vector, weighted distance, adaptive k."""

    PA = {k: 0.0 for k in qpv2.PREANALYSIS_KEYS}

    def test_preanalysis_vector_is_25_wide_with_the_derived_logs_last(self):
        pa = dict(self.PA, pa_share_flat=0.25, pa_edge_mean=0.5, pa_noise_mean=1.9)
        v = qpv2.preanalysis_vector(pa)
        self.assertEqual(len(v), 25)
        self.assertAlmostEqual(v[22], math.log(0.5 + 1e-4))
        self.assertAlmostEqual(v[23], math.log(0.75 + 1e-3))
        self.assertAlmostEqual(v[24], math.log(2.0))
        self.assertEqual(len(qpv2.feature_names("source+transform")), 19)
        self.assertEqual(len(qpv2.feature_names("source+transform+preanalysis")), 44)
        self.assertEqual(qpv2.feature_names("source+transform+preanalysis")[19], "pa_share_flat")

    def test_feature_vector_appends_the_structure_vector(self):
        sf = {"width": 640, "height": 480, "grayscale": False, "luma_variance_q10": 1e-6,
              "luma_variance_q50": 1e-4, "luma_variance_q90": 1e-2, "chroma_variance_q50": 1e-5,
              "flat_fraction": 0.1, "edge_proxy": 1e-2, "preanalysis": self.PA}
        tf = {"blocks": 4800, "chroma_ac_ratio": 0.15, "dc_variance_y": 0.01, "directional_asymmetry": 0.2,
              "high_low_ratio": 0.3, "ln_ac_y_mean": -5.0, "ln_ac_y_q50": -6.0, "ln_ac_y_q90": -4.0,
              "ln_ac_y_q99": -3.0, "near_zero_frac_1e2": 0.8, "near_zero_frac_1e3": 0.6}
        base = qpv2.feature_vector(sf, "source+transform", tf)
        full = qpv2.feature_vector(sf, "source+transform+preanalysis", tf)
        self.assertEqual(full[:19], base)
        self.assertEqual(len(full), 44)
        with self.assertRaises(ValueError):
            qpv2.feature_vector(dict(sf, preanalysis=None), "source+transform+preanalysis", tf)

    def test_frozen_standardizer_is_used_verbatim_and_range_follows_cases(self):
        rows = []
        for i, image in enumerate(("a", "b", "c")):
            sf = {"width": 1024 + 512 * i, "height": 512, "grayscale": False, "luma_variance_q10": 1e-6,
                  "luma_variance_q50": 1e-4 * (i + 1), "luma_variance_q90": 1e-2, "chroma_variance_q50": 1e-5,
                  "flat_fraction": 0.1 * i, "edge_proxy": 1e-2}
            tf = {"blocks": 4800, "chroma_ac_ratio": 0.15, "dc_variance_y": 0.01, "directional_asymmetry": 0.2,
                  "high_low_ratio": 0.3, "ln_ac_y_mean": -5.0, "ln_ac_y_q50": -6.0, "ln_ac_y_q90": -4.0,
                  "ln_ac_y_q99": -3.0, "near_zero_frac_1e2": 0.8, "near_zero_frac_1e3": 0.6}
            for t in qpv2.TARGET_KNOTS:
                rows.append({"image_id": image, "family_id": image, "split": "calibration", "class": "photo",
                             "target": t, "state": "crossed", "crossing_scale": 1.0 + 0.1 * i, "beta": 0.9,
                             "source_features": sf, "transform_features": tf})
        refit = qpv2.build_cases(rows, "source+transform")
        dim = len(refit["centers"])
        frozen = qpv2.build_cases(rows, "source+transform", ([0.0] * dim, [2.0] * dim))
        self.assertEqual(frozen["centers"], [0.0] * dim)
        self.assertEqual(frozen["scales"], [2.0] * dim)
        raw = qpv2.feature_vector(rows[0]["source_features"], "source+transform", rows[0]["transform_features"])
        self.assertAlmostEqual(frozen["cases"][0]["z"][0], raw[0] / 2.0)
        lo, hi = frozen["z_range"][0]
        self.assertLessEqual(lo, frozen["cases"][0]["z"][0])
        self.assertGreaterEqual(hi, frozen["cases"][-1]["z"][0])
        self.assertNotEqual(refit["scales"], frozen["scales"])

    def test_weighted_distance_and_adaptive_cut(self):
        n_knots = len(qpv2.TARGET_KNOTS)
        cases = [
            {"id": "near-in-x", "z": [0.1, 5.0], "ln_crossing": [1.0] * n_knots, "ln_beta": [0.0] * n_knots},
            {"id": "near-in-y", "z": [5.0, 0.1], "ln_crossing": [3.0] * n_knots, "ln_beta": [0.0] * n_knots},
        ]
        z = [0.0, 0.0]
        # Unweighted: both at the same distance; the tie goes to table order and k=2 blends.
        both = qpv2.cases_predict(None, cases, z, 85.0, k=2, eps=0.05)
        self.assertAlmostEqual(both["ln_crossing"], 2.0)
        # Weight 0 on the second feature makes the first case the only near one.
        wx = qpv2.cases_predict(None, cases, z, 85.0, k=2, eps=0.05, weights=[1.0, 0.0])
        self.assertLess(abs(wx["ln_crossing"] - 1.0), 0.15)
        # The adaptive cut drops a neighbour further than ratio x the nearest.
        cut = qpv2.cases_predict(None, cases, z, 85.0, k=2, eps=0.05, weights=[1.0, 0.0], ratio=1.5)
        self.assertEqual(cut["neighbours"], ["near-in-x"])
        self.assertEqual(cut["ln_crossing"], 1.0)

    def test_generated_table_declares_its_geometry(self):
        n_knots = len(qpv2.TARGET_KNOTS)
        table = {"centers": [0.0, 0.0], "scales": [1.0, 1.0], "z_range": [(-1.0, 1.0), (-1.0, 1.0)],
                 "cases": [{"id": "a", "z": [0.0, 0.0], "ln_crossing": [1.0] * n_knots, "ln_beta": [0.0] * n_knots}],
                 "feature_set": "source+transform+preanalysis"}
        prov = {"labels_sha256": "x", "generated_at": "now", "git": {"commit": "c", "dirty": False}}
        rust = qpv2.generate_cases_rust(table, prov, 2, 0.05, ["calibration"], [1.0, 0.5], 1.5, 0.6)
        self.assertIn("pub const QPV2_CASES_FEATURE_WEIGHTS: [f64; 2] = [1.0, 0.5];", rust)
        self.assertIn("pub const QPV2_CASES_NEIGHBOUR_RATIO: f64 = 1.5;", rust)
        self.assertIn("pub const QPV2_CASES_SPREAD_FALLBACK: f64 = 0.6;", rust)
        self.assertIn("feature_schema: qpv2-stp/1", rust)


if __name__ == "__main__":
    unittest.main()
