import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from modelarena.drift import compare, read, render, spans


class ChangeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "examples.jsonl"

    def rows(self, *items):
        self.file.write_text("\n".join(json.dumps(r) for r in items), encoding="utf-8")
        return read(self.file)

    def test_join_uses_all_three_parts_of_the_key(self):
        row = dict(item_id="id", text="a")
        other = dict(row, temperature=0.3, text="b")
        third = dict(row, sample=1, text="c")
        a = self.rows(row, other, third)
        b = self.rows(third, row, other)
        out = compare(a, b)
        self.assertEqual(out["counts"]["changed"], 0)
        self.assertEqual(out["counts"]["paired"], 3)
        self.assertEqual(out["rows"][0]["after"]["line"], 2)
        self.assertEqual(out["counts"]["graded_pairs"], 0)

    def test_coverage_and_grade_changes_are_distinct(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        a, b = read(root / "first.jsonl"), read(root / "second.jsonl")
        out = compare(a, b)
        self.assertEqual(out["counts"], dict(paired=10, changed=6, spacing_only=1,
                         graded_pairs=9, grade_only=1, lost=1, fixed=2, added=1, missing=1))
        self.assertEqual(compare(b, a)["counts"]["lost"], 2)
        self.assertEqual(sum(r["status"] == "grade_only" for r in out["rows"]), 1)
        self.assertNotIn("Refund within", render(out))
        self.assertNotIn("purchase order", json.dumps(out))

    def test_bad_keys_numbers_and_types(self):
        row = dict(item_id="id", text="a")
        with self.assertRaisesRegex(ValueError, "duplicate item"):
            self.rows(row, dict(row, temperature=0.0))
        for field, bad in (("item_id"," "), ("sample",True), ("temperature",float("inf")),
                           ("tokens",-1), ("correct",1), ("text",["x"]), ("text","\ud800")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.rows({**row, field:bad})
        for broken in ('{"item_id":"a","text":"x","text":"y"}', '{', '[]', ' '):
            self.file.write_text(broken, encoding="utf-8")
            with self.assertRaises(ValueError):
                read(self.file)

    def test_lossless_alignment_for_unicode_repetition_spacing_and_empty_text(self):
        for left, right in [("","test"), ("aa\ná","bb á"), ("a "*300,"a "*400),
                            ("é", "é"), ("",""), ("(x)   1","(y) 2")]:
            a, b = spans(left,right)
            self.assertEqual("".join(p for _,p in a), left)
            self.assertEqual("".join(p for _,p in b), right)

    def test_html_treats_input_as_data(self):
        value = "</script><script>alert(1)</script>"
        data = self.rows(dict(item_id=value,text=value))
        html = render(compare(data, data, True))
        self.assertNotIn(value, html)
        self.assertEqual(html.count("</script>"), 1)
        self.assertIn(r"\u003c/script>", html)

    def test_cli_rejects_output_collision(self):
        path = self.file.with_suffix(".json")
        source = '{"item_id":"a","text":"a"}'
        path.write_text(source, encoding="utf-8")
        job = subprocess.run([sys.executable,"-m","modelarena.drift",path,path,"--out",path],
                             capture_output=True,text=True)
        self.assertNotEqual(job.returncode,0)
        self.assertIn("separate",job.stderr)
        self.assertEqual(path.read_text(encoding="utf-8"), source)

    def run_drift(self):
        self.rows(dict(item_id="a", text="same"))
        return subprocess.run(
            [sys.executable, "-m", "modelarena.drift", self.file, self.file, "--out", self.file],
            capture_output=True, text=True,
        )

    def test_cli_allows_identical_inputs_and_distinct_reports(self):
        job = self.run_drift()
        self.assertEqual(job.returncode, 0, job.stderr)
        self.assertEqual(json.loads(job.stdout)["paired"], 1)
        self.assertTrue(self.file.with_suffix(".html").is_file())
        self.assertTrue(self.file.with_suffix(".json").is_file())

    def check_linked_reports(self, link):
        data = self.file.with_suffix(".json")
        page = self.file.with_suffix(".html")
        data.write_bytes(b"previous report")
        try:
            link(page, data)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(str(exc))
        job = self.run_drift()
        self.assertEqual(job.returncode, 2, job.stderr)
        self.assertIn("separate", job.stderr)
        self.assertEqual(data.read_bytes(), b"previous report")
        self.assertEqual(page.read_bytes(), b"previous report")

    def test_cli_rejects_hardlinked_reports_before_either_write(self):
        self.check_linked_reports(Path.hardlink_to)

    def test_cli_rejects_symlinked_reports_before_either_write(self):
        self.check_linked_reports(Path.symlink_to)
