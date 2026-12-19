"""CLI entrypoint for ModelArena."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .data import generate_synthetic_dataset
from .ingest import read_predictions
from .engine import render_html_report, run_arena, save_json_report


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="modelarena",
        description="Offline model comparison with paired significance, calibration, and Pareto analysis.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    benchmark = sub.add_parser("benchmark", help="Compare four synthetic models.")
    benchmark.add_argument("--queries", type=int, default=600)
    compare = sub.add_parser("compare", help="Compare a CSV of binary predictions.")
    compare.add_argument("input", type=Path)
    for command in (benchmark, compare):
        command.add_argument("--resamples", type=int, default=2000)
        command.add_argument("--html-out", type=Path, default="reports/arena_report.html")
        command.add_argument("--json-out", type=Path, default="reports/arena_report.json")

    args = parser.parse_args()
    if args.resamples < 1 or getattr(args, "queries", 1) < 1:
        parser.error("queries and resamples must be positive")
    paths = [args.html_out, args.json_out]
    if args.cmd == "compare":
        paths.append(args.input)
    try:
        for i, path in enumerate(paths):
            for other in paths[:i]:
                if path.resolve() == other.resolve() or (
                    path.exists() and other.exists() and path.samefile(other)
                ):
                    parser.error("input, HTML and JSON must be different files")
        t0 = time.perf_counter()
        if args.cmd == "compare":
            with args.input.open(encoding="utf-8-sig", newline="") as stream:
                ds = read_predictions(stream)
        else:
            ds = generate_synthetic_dataset(n_queries=args.queries)
        report = run_arena(ds, n_resamples=args.resamples)
        report["source"] = "csv" if args.cmd == "compare" else "synthetic"
        report["runtime_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        save_json_report(report, args.json_out)
        render_html_report(report, args.html_out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
