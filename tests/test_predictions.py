"""Regression tests for CSV pairing and the public CLI."""

import csv
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from modelarena.data import generate_synthetic_dataset
from modelarena.engine import outcome_counts, render_html_report, run_arena
from modelarena.ingest import COLUMNS, read_predictions

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "routing.csv"
HEADER = ",".join(COLUMNS) + "\n"
SIMPLE = "q1,easy,1,a,0.5,9,0\nq1,easy,1,b,0.4999,1,0.02\n"


def parse(body):
    return read_predictions(io.StringIO(HEADER + body))


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "modelarena.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
    )


class PredictionLogTests(unittest.TestCase):
    def test_threshold_and_zero_cost(self):
        data = parse(SIMPLE)
        self.assertEqual(data.predictions["a"][0].pred, 1)
        self.assertEqual(data.predictions["b"][0].pred, 0)
        self.assertEqual(data.predictions["a"][0].cost_usd, 0)
        self.assertEqual(data.pairwise_matches, [])

    def test_shuffled_rows_and_reordered_columns_are_equivalent(self):
        raw = SAMPLE.read_text(encoding="utf-8")
        header, *rows = list(csv.reader(io.StringIO(raw)))
        random.Random(42).shuffle(rows)
        mixed = io.StringIO()
        csv.writer(mixed).writerows(row[::-1] for row in [header, *rows])
        mixed.seek(0)
        original = read_predictions(io.StringIO(raw))
        permuted = read_predictions(mixed)
        self.assertEqual(original, permuted)
        self.assertEqual(run_arena(original, n_resamples=200), run_arena(permuted, n_resamples=200))

    def test_bad_shape_or_bad_numbers_fail(self):
        invalid = [
            "", HEADER, HEADER.replace("label", "slice") + SIMPLE, HEADER + SIMPLE[:22],
            HEADER + SIMPLE + "q2,easy,0,a,0.3,1,1\n", HEADER + SIMPLE + SIMPLE,
            HEADER + 'q1,"unclosed,1,a,1,0,0\n', HEADER + SIMPLE.replace("9,0", "9,0,1"),
            HEADER + SIMPLE.replace("1,b", "0,b"), HEADER + SIMPLE.replace("easy,1,b", "new,1,b"),
        ]
        for old, new in [
            ("q1", " "), ("easy", ""), ("1,b", "1, "), ("1,b", "2,b"), ("0.5", "-0.01"),
            ("0.5", "1.01"), ("0.5", "NaN"), ("0.5", "bad"), ("9,0", "inf,0"),
            ("9,0", "-1,0"), ("9,0", "9,-1"), ("9,0", "9,1e999"),
        ]:
            invalid.append(HEADER + SIMPLE.replace(old, new))
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_predictions(io.StringIO(raw))

    def test_physical_line_and_quoted_fields(self):
        rows = SIMPLE.replace("easy", '"last, first"')
        self.assertEqual(parse(rows).slices, ["last, first"])
        with self.assertRaisesRegex(ValueError, "line 5: duplicate"):
            parse("\n" + rows + rows)

    def test_no_fabricated_votes_and_no_individual_ids_in_report(self):
        report = run_arena(parse(SIMPLE.replace("q1", "unique-case-321")), n_resamples=50)
        self.assertIsNone(report["position_bias"])
        self.assertTrue(all(row["bt_rating"] is None for row in report["leaderboard"]))
        self.assertNotIn("unique-case-321", json.dumps(report))

    def test_query_group_cannot_mask_overall_results(self):
        data = parse(SIMPLE.replace("easy", "__global__"))
        pair = run_arena(data, n_resamples=10)["pairwise_tests"][0]
        self.assertEqual(pair["outcomes"]["overall"]["a_only"], 1)
        self.assertEqual(pair["outcomes"]["slices"]["__global__"]["a_only"], 1)
        self.assertEqual(pair["verdict"], "inconclusive")

    def test_holm_family_keeps_two_identical_display_names(self):
        names = ["a", "a vs b", "b vs c", "c"]
        data = parse("".join(f"q,x,1,{m},0.6,1,0\n" for m in names))
        with patch("modelarena.engine.paired_randomization_pvalue",
                   side_effect=[0.01, 0.02, 0.03, 0.11, 0.25, 0.8]):
            rows = run_arena(data, n_resamples=10)["pairwise_tests"]
        self.assertEqual([p["pair"] for p in rows].count("a vs b vs c"), 2)
        self.assertEqual([p["holm_p"] for p in rows], [0.06, 0.10, 0.12, 0.33, 0.5, 0.8])
        self.assertTrue(all(p["verdict"] == "inconclusive" for p in rows))

    def test_improvements_and_losses_are_paired(self):
        with SAMPLE.open(encoding="utf-8") as stream:
            data = read_predictions(stream)
        report = run_arena(data, n_resamples=200, alpha=0.1)
        pair = report["pairwise_tests"][0]
        self.assertNotIn("ci_95", pair)
        self.assertEqual(pair["model_a"], "baseline")
        self.assertAlmostEqual(pair["delta_acc"], -0.2)
        self.assertEqual(pair["outcomes"]["overall"],
                         dict(both_correct=4, a_only=2, b_only=4, both_wrong=0))
        self.assertEqual(pair["outcomes"]["slices"]["priority"]["a_only"], 2)
        self.assertEqual(report["slice_sizes"], {"standard": 8, "priority": 2})

    def test_accuracy_leader_is_independent_of_ratings(self):
        report = run_arena(generate_synthetic_dataset(), n_resamples=20)
        self.assertEqual(report["leaderboard"][0]["model"], "overconf-fast")
        self.assertEqual(report["accuracy_leader"], "calibrated-mid")
        failed = {(r["model"], r["slice"]) for r in report["slice_regressions"]}
        self.assertEqual(failed, {("legacy-base", "medium"), ("legacy-base", "hard"),
                                  ("overconf-fast", "hard")})
        for pair in report["pairwise_tests"]:
            counts = pair["outcomes"]["overall"]
            self.assertEqual(sum(counts.values()), 600)
            change = (counts["a_only"] - counts["b_only"]) / 600
            self.assertEqual(round(change, 4), pair["delta_acc"])

    def test_frontier_uses_unrounded_measurements(self):
        ds = parse("q,easy,1,a,0.6,1.0001,0\nq,easy,1,b,0.6,1.0002,0\n")
        self.assertEqual(run_arena(ds, n_resamples=5)["pareto_optimal_models"], ["a"])

    def test_lengths_and_invalid_configuration(self):
        data = parse(SIMPLE)
        for kwargs in [{"n_resamples": 0}, {"alpha": 1}, {"alpha": 0}]:
            with self.assertRaises(ValueError):
                run_arena(data, **kwargs)
        data.predictions["b"].clear()
        with self.assertRaises(ValueError):
            run_arena(data)
        with self.assertRaises(ValueError):
            outcome_counts([1], [0, 1], ["a"])

    def test_markup_in_labels_round_trips_as_data(self):
        text = "</script><strong>sample & text</strong>"
        ds = parse(SIMPLE.replace("easy", text))
        with tempfile.TemporaryDirectory() as tmp:
            doc = render_html_report(run_arena(ds, n_resamples=5), Path(tmp)/"x.html")
            source = doc.read_text(encoding="utf-8")
            self.assertNotIn(text, source)
            payload = source.split('type="application/json">')[1].split("</script>")[0]
            self.assertIn(text, json.loads(payload)["slice_sizes"])

    def test_cli_handles_bom_and_protects_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output, html = [Path(tmp) / x for x in ("data.csv", "a.json", "a.html")]
            source.write_text(HEADER + SIMPLE, encoding="utf-8-sig")
            args = ["compare", source, "--resamples", "20", "--html-out", html, "--json-out", output]
            result = invoke(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), json.loads(output.read_text()))
            self.assertIn("ModelArena", html.read_text(encoding="utf-8"))
            before = source.read_bytes()
            for dest in [source, html]:
                self.assertEqual(invoke(*args[:-1], dest).returncode, 2)
            self.assertEqual(source.read_bytes(), before)
            old = output.read_bytes()
            source.write_text(HEADER + SIMPLE + SIMPLE, encoding="utf-8")
            broken = invoke(*args)
            self.assertEqual(broken.returncode, 2)
            self.assertIn("duplicate", broken.stderr)
            self.assertEqual(old, output.read_bytes())


if __name__ == "__main__":
    unittest.main()
