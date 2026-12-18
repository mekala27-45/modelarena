import tempfile
import unittest
from pathlib import Path

from modelarena.data import generate_synthetic_dataset
from modelarena.engine import render_html_report, run_arena
from modelarena.metrics import (
    accuracy,
    brier_score,
    expected_calibration_error,
    holm_bonferroni,
    log_loss,
    macro_f1,
    paired_bootstrap_ci,
    paired_randomization_pvalue,
)
from modelarena.ranking import bradley_terry_ratings, pareto_frontier, position_bias_audit


class TestMetrics(unittest.TestCase):
    def test_classification_and_calibration(self):
        y_true = [1, 0, 1, 0]
        y_pred = [1, 0, 1, 1]
        probs = [0.9, 0.1, 0.8, 0.6]
        self.assertAlmostEqual(accuracy(y_true, y_pred), 0.75)
        self.assertGreater(macro_f1(y_true, y_pred), 0.7)
        self.assertLess(brier_score(y_true, probs), 0.15)
        self.assertLess(log_loss(y_true, probs), 0.45)
        self.assertGreaterEqual(expected_calibration_error(y_true, probs, bins=4), 0.0)

    def test_paired_tests_detect_real_gap_and_null(self):
        same_a = [1.0, 0.0, 1.0, 0.0] * 25
        delta, lo, hi = paired_bootstrap_ci(same_a, same_a, n_resamples=300, seed=1)
        self.assertEqual(delta, 0.0)
        self.assertEqual(lo, 0.0)
        self.assertEqual(hi, 0.0)
        self.assertEqual(paired_randomization_pvalue(same_a, same_a, n_resamples=300), 1.0)

        better = [1.0] * 80 + [0.0] * 20
        worse = [0.0] * 50 + [1.0] * 50
        delta2, lo2, hi2 = paired_bootstrap_ci(better, worse, n_resamples=500, seed=2)
        self.assertGreater(delta2, 0.2)
        self.assertGreater(lo2, 0.0)
        self.assertGreater(hi2, lo2)
        self.assertLess(paired_randomization_pvalue(better, worse, n_resamples=500, seed=2), 0.01)

    def test_holm_bonferroni_monotonic(self):
        adj = holm_bonferroni({"p1": 0.01, "p2": 0.03, "p3": 0.20})
        self.assertAlmostEqual(adj["p1"], 0.03)
        self.assertAlmostEqual(adj["p2"], 0.06)
        self.assertAlmostEqual(adj["p3"], 0.20)


class TestRankingAndEngine(unittest.TestCase):
    def test_bradley_terry_orders_true_strength(self):
        matches = [("top", "mid", "a")] * 10 + [("mid", "low", "a")] * 10 + [("top", "low", "a")] * 10
        ratings = bradley_terry_ratings(["top", "mid", "low"], matches)
        self.assertGreater(ratings["top"], ratings["mid"])
        self.assertGreater(ratings["mid"], ratings["low"])

    def test_position_bias_audit_detects_slot_skew(self):
        matches = [("m1", "m2", "a")] * 9 + [("m1", "m2", "b")]
        audit = position_bias_audit(matches)
        self.assertAlmostEqual(audit["slot_a_win_rate"], 0.9)
        self.assertAlmostEqual(audit["skew_from_balanced"], 0.4)

    def test_pareto_frontier_excludes_dominated_model(self):
        rows = [
            {"model": "fast", "quality": 0.80, "cost_per_1k": 0.2, "p95_ms": 80.0},
            {"model": "best", "quality": 0.90, "cost_per_1k": 2.0, "p95_ms": 400.0},
            {"model": "dominated", "quality": 0.78, "cost_per_1k": 1.0, "p95_ms": 200.0},
        ]
        self.assertEqual(set(pareto_frontier(rows)), {"fast", "best"})

    def test_end_to_end_arena_and_html_report(self):
        ds = generate_synthetic_dataset(n_queries=240, seed=7)
        report = run_arena(ds, n_resamples=300)
        self.assertEqual(len(report["leaderboard"]), 4)
        self.assertEqual(len(report["pairwise_tests"]), 6)
        self.assertTrue(report["pareto_optimal_models"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.html"
            render_html_report(report, out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("ModelArena Offline Comparison", text)
            self.assertIn("frontier-v2", text)


if __name__ == "__main__":
    unittest.main()
