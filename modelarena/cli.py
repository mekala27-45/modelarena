"""CLI entrypoint for ModelArena."""

from __future__ import annotations

import argparse
import json
import time

from .data import generate_synthetic_dataset
from .engine import render_html_report, run_arena, save_json_report


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="modelarena",
        description="Offline model comparison with paired significance, calibration, and Pareto analysis.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark", help="Run deterministic offline benchmark and print summary.")
    p_bench.add_argument("--queries", type=int, default=600)
    p_bench.add_argument("--resamples", type=int, default=2000)
    p_bench.add_argument("--html-out", default="reports/arena_report.html")
    p_bench.add_argument("--json-out", default="reports/arena_report.json")

    args = parser.parse_args()
    t0 = time.perf_counter()
    ds = generate_synthetic_dataset(n_queries=args.queries)
    report = run_arena(ds, n_resamples=args.resamples)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report["runtime_ms"] = round(elapsed_ms, 2)

    save_json_report(report, args.json_out)
    render_html_report(report, args.html_out)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
