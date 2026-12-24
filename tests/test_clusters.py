"""Paired inference with repeated queries from the same session."""

from dataclasses import replace
import io
from itertools import chain, product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from modelarena.engine import render_html_report, run_arena
from modelarena.ingest import read_predictions
from modelarena.metrics import paired_bootstrap_ci, paired_randomization_pvalue


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "clustered.csv"
CSV = SAMPLE.read_text(encoding="utf-8")
GROUPS = ["session-alpha"] * 8 + ["session-beta"] * 3 + ["session-gamma"]
CANDIDATE = [1] * 8 + [0, 0, 1, 0]
BASELINE = [0] * 8 + [1, 1, 1, 0]


class ClusterTests(unittest.TestCase):
    def test_groups_follow_queries_across_models_slices_and_shuffled_rows(self):
        data = read_predictions(io.StringIO(CSV))
        self.assertEqual(data.query_ids, [f"q{i:02}" for i in range(1, 13)])
        self.assertEqual(data.cluster_ids, GROUPS)
        header, *rows = CSV.splitlines()
        random.Random(91).shuffle(rows)
        mixed = "\n".join(",".join(row.split(",")[::-1]) for row in [header, *rows])
        shuffled = read_predictions(io.StringIO(mixed))
        self.assertEqual(data, shuffled)
        report = run_arena(data, n_resamples=100)
        self.assertEqual(report, run_arena(shuffled, n_resamples=100))
        self.assertEqual(report["resampling"], dict(unit="cluster", n_clusters=3, largest_cluster=8))
        self.assertEqual(report["slice_sizes"], {"standard": 6, "priority": 6})
        pair, = report["pairwise_tests"]
        self.assertEqual((pair["model_a"], pair["delta_acc"]), ("baseline", -0.5))
        self.assertEqual(pair["outcomes"]["overall"],
                         dict(both_correct=1, a_only=2, b_only=8, both_wrong=1))
        self.assertEqual((pair["raw_p"], pair["verdict"]), (1.0, "inconclusive"))
        with tempfile.TemporaryDirectory() as tmp:
            html = render_html_report(report, Path(tmp) / "report.html").read_text(encoding="utf-8")
            self.assertIn("3 clusters. The largest contains 8 queries", html)
            for name in set(GROUPS):
                self.assertNotIn(name, json.dumps(report))
                self.assertNotIn(name, html)

    def test_bad_cluster_columns_and_conflicting_assignments(self):
        duplicate = "\n".join(row + "," + row.rsplit(",", 1)[1] for row in CSV.splitlines())
        for invalid in (
            duplicate,
            CSV.replace("session-alpha", " ", 1),
            CSV.replace(",session-alpha", "", 1),
            CSV.replace("session-alpha", "session-beta", 1),
            CSV.replace("session-beta", "session-alpha").replace("session-gamma", "session-alpha"),
        ):
            with self.subTest(first_row=invalid.splitlines()[1]), self.assertRaises(ValueError):
                run_arena(read_predictions(io.StringIO(invalid)), n_resamples=10)

    def test_invalid_import_preserves_both_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text(CSV.replace("session-alpha", "session-beta", 1), encoding="utf-8")
            outputs = [path.with_suffix(ext) for ext in (".json", ".html")]
            for out in outputs:
                out.write_bytes(b"existing")
            result = subprocess.run([
                sys.executable, "-m", "modelarena.cli", "compare", path,
                "--json-out", outputs[0], "--html-out", outputs[1],
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("conflicting cluster_id", result.stderr)
            for out in outputs:
                self.assertEqual(out.read_bytes(), b"existing")

    def test_programmatic_ids_are_checked_and_renaming_preserves_draws(self):
        data = read_predictions(io.StringIO(CSV))
        for ids in (GROUPS[:-1], [" "] * 12, ["a"] * 12, "abcdefghijkl", [None] * 12):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                run_arena(replace(data, cluster_ids=ids), n_resamples=5)
        renamed = replace(data, cluster_ids=["z "] * 8 + [" a"] * 3 + ["b"])
        self.assertEqual(run_arena(data, n_resamples=27), run_arena(renamed, n_resamples=27))

    def test_singleton_clusters_reproduce_legacy_inference(self):
        plain = "\n".join(row.rsplit(",", 1)[0] for row in CSV.splitlines())
        legacy = read_predictions(io.StringIO(plain))
        self.assertIsNone(legacy.cluster_ids)
        original = run_arena(legacy, n_resamples=101, seed=17)
        self.assertNotIn("resampling", original)
        header, *rows = plain.splitlines()
        singles = [header + ",cluster_id", *(r + "," + r.split(",")[0] for r in rows)]
        data = read_predictions(io.StringIO("\n".join(singles)))
        report = run_arena(data, n_resamples=101, seed=17)
        self.assertEqual(report.pop("resampling"), dict(unit="cluster", n_clusters=12, largest_cluster=1))
        self.assertEqual(report, original)

    def test_bootstrap_recomputes_the_number_of_queries_in_each_draw(self):
        # Two copies of beta and one of alpha yield (-2 - 2 + 8) / (3 + 3 + 8).
        with patch("modelarena.metrics.random.Random") as rng:
            rng.return_value.randrange.side_effect = [1, 1, 0]
            observed, low, high = paired_bootstrap_ci(
                CANDIDATE, BASELINE, cluster_ids=GROUPS, n_resamples=1
            )
        self.assertEqual(observed, 0.5)
        self.assertAlmostEqual(low, 4 / 14)
        self.assertAlmostEqual(high, 4 / 14)

    def test_one_sign_per_cluster_and_finite_sample_correction(self):
        # For (+8, -2, 0), every sign choice is at least as extreme as +6.
        # For (+8, +3, +1), only two of eight choices reach magnitude 12.
        for a, b, expected in ((CANDIDATE, BASELINE, 1.0), ([1] * 12, [0] * 12, 3 / 9)):
            with self.subTest(expected=expected), patch("modelarena.metrics.random.Random") as rng:
                rng.return_value.random.side_effect = chain.from_iterable(product((0.1, 0.9), repeat=3))
                p = paired_randomization_pvalue(a, b, cluster_ids=GROUPS, n_resamples=8)
                self.assertAlmostEqual(p, expected)
                self.assertEqual(rng.return_value.random.call_count, 24)

    def test_metric_inputs_must_align_and_have_independent_groups(self):
        for metric in (paired_bootstrap_ci, paired_randomization_pvalue):
            for groups in (GROUPS[:-1], ["same"] * 12, [" "] + GROUPS[1:]):
                with self.subTest(metric=metric.__name__, labels=groups), self.assertRaises(ValueError):
                    metric(CANDIDATE, BASELINE, cluster_ids=groups, n_resamples=5)
