"""Offline model comparison engine and static HTML/JSON report builder."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Dict, List

from .data import ArenaDataset
from .metrics import (
    accuracy,
    brier_score,
    expected_calibration_error,
    holm_bonferroni,
    log_loss,
    macro_f1,
    mean,
    paired_bootstrap_ci,
    paired_cohens_d,
    paired_randomization_pvalue,
    percentile,
)
from .ranking import bradley_terry_ratings, pareto_frontier, position_bias_audit


def run_arena(
    dataset: ArenaDataset,
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    regression_drop_limit: float = 0.08,
    seed: int = 42,
) -> Dict[str, object]:
    """Run full offline statistical evaluation over an ArenaDataset."""
    models = list(dataset.predictions.keys())
    bt_scores = bradley_terry_ratings(models, dataset.pairwise_matches)
    bias = position_bias_audit(dataset.pairwise_matches)
    unique_slices = sorted(set(dataset.slices))

    leaderboard: List[Dict[str, object]] = []
    per_item_correct: Dict[str, List[float]] = {}

    for model in models:
        preds = dataset.predictions[model]
        y_pred = [p.pred for p in preds]
        probs = [p.prob for p in preds]
        lats = [p.latency_ms for p in preds]
        costs = [p.cost_usd for p in preds]
        correct_vec = [1.0 if p == t else 0.0 for p, t in zip(y_pred, dataset.y_true)]
        per_item_correct[model] = correct_vec

        slice_acc: Dict[str, float] = {}
        for sl in unique_slices:
            idxs = [i for i, s in enumerate(dataset.slices) if s == sl]
            slice_acc[sl] = round(mean([correct_vec[i] for i in idxs]), 4)

        acc = accuracy(dataset.y_true, y_pred)
        leaderboard.append(
            {
                "model": model,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1(dataset.y_true, y_pred), 4),
                "brier": round(brier_score(dataset.y_true, probs), 4),
                "log_loss": round(log_loss(dataset.y_true, probs), 4),
                "ece": round(expected_calibration_error(dataset.y_true, probs), 4),
                "bt_rating": bt_scores[model],
                "p95_ms": round(percentile(lats, 95), 2),
                "cost_per_1k": round(sum(costs) * (1000.0 / max(1, len(costs))), 4),
                "quality": round(acc, 4),
                "slice_accuracy": slice_acc,
            }
        )

    leaderboard.sort(key=lambda row: float(row["bt_rating"]), reverse=True)
    frontier = set(pareto_frontier(leaderboard))
    for row in leaderboard:
        row["pareto_optimal"] = row["model"] in frontier

    raw_pvals: Dict[str, float] = {}
    pair_rows: List[Dict[str, object]] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i], models[j]
            sa, sb = per_item_correct[ma], per_item_correct[mb]
            delta, ci_lo, ci_hi = paired_bootstrap_ci(
                sa, sb, n_resamples=n_resamples, alpha=alpha, seed=seed + i * 31 + j
            )
            pval = paired_randomization_pvalue(
                sa, sb, n_resamples=n_resamples, seed=seed + i * 31 + j
            )
            d = paired_cohens_d(sa, sb)
            key = f"{ma} vs {mb}"
            raw_pvals[key] = pval
            pair_rows.append(
                {
                    "pair": key,
                    "model_a": ma,
                    "model_b": mb,
                    "delta_acc": round(delta, 4),
                    "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
                    "cohens_d": round(d, 3),
                    "raw_p": round(pval, 5),
                }
            )

    adj_pvals = holm_bonferroni(raw_pvals)
    for row in pair_rows:
        adj_p = adj_pvals[str(row["pair"])]
        row["holm_p"] = round(adj_p, 5)
        if adj_p < alpha:
            row["verdict"] = f"{row['model_a']} wins" if float(row["delta_acc"]) > 0 else f"{row['model_b']} wins"
        else:
            row["verdict"] = "statistical tie"

    # Flag models that look competitive overall but drop sharply on a hard slice vs leader.
    leader = leaderboard[0]
    slice_regressions: List[Dict[str, object]] = []
    for row in leaderboard[1:]:
        for sl in unique_slices:
            lead_val = float(leader["slice_accuracy"][sl])  # type: ignore[index]
            cur_val = float(row["slice_accuracy"][sl])  # type: ignore[index]
            drop = lead_val - cur_val
            if drop >= regression_drop_limit:
                slice_regressions.append(
                    {
                        "model": row["model"],
                        "slice": sl,
                        "leader": leader["model"],
                        "leader_acc": round(lead_val, 4),
                        "model_acc": round(cur_val, 4),
                        "drop": round(drop, 4),
                    }
                )

    return {
        "n_queries": len(dataset.query_ids),
        "n_resamples": n_resamples,
        "alpha": alpha,
        "pareto_optimal_models": sorted(frontier),
        "position_bias": bias,
        "leaderboard": leaderboard,
        "pairwise_tests": pair_rows,
        "slice_regressions": slice_regressions,
    }


def render_html_report(report: Dict[str, object], output_path: str | Path) -> Path:
    """Write a self-contained static HTML report for quick inspection."""
    rows_html = []
    for row in report["leaderboard"]:  # type: ignore[index]
        badge = "Pareto" if row["pareto_optimal"] else "Dominated"
        rows_html.append(
            f"<tr><td>{html.escape(str(row['model']))}</td>"
            f"<td>{row['accuracy']:.4f}</td>"
            f"<td>{row['macro_f1']:.4f}</td>"
            f"<td>{row['brier']:.4f}</td>"
            f"<td>{row['ece']:.4f}</td>"
            f"<td>{row['bt_rating']:.1f}</td>"
            f"<td>{row['p95_ms']:.1f} ms</td>"
            f"<td>${row['cost_per_1k']:.3f}</td>"
            f"<td>{badge}</td></tr>"
        )

    pairs_html = []
    for p in report["pairwise_tests"]:  # type: ignore[index]
        ci = p["ci_95"]
        pairs_html.append(
            f"<tr><td>{html.escape(str(p['pair']))}</td>"
            f"<td>{p['delta_acc']:+.4f}</td>"
            f"<td>[{ci[0]:+.4f}, {ci[1]:+.4f}]</td>"
            f"<td>{p['cohens_d']:+.3f}</td>"
            f"<td>{p['holm_p']:.5f}</td>"
            f"<td>{html.escape(str(p['verdict']))}</td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ModelArena Offline Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 28px; background: #0f1419; color: #e6edf3; }}
    table {{ border-collapse: collapse; width: 100%; margin: 14px 0 28px; font-family: ui-monospace, monospace; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #263241; padding: 8px 10px; text-align: left; }}
    th {{ color: #8b9bb0; }}
    h1 {{ margin-top: 0; }}
    .meta {{ color: #8b9bb0; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>ModelArena Offline Comparison</h1>
  <p class="meta">Queries: {report['n_queries']} | Bootstrap resamples: {report['n_resamples']} | Alpha: {report['alpha']} | Pareto optimal: {html.escape(', '.join(report['pareto_optimal_models']))}</p>
  <h2>Leaderboard</h2>
  <table>
    <thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Brier</th><th>ECE</th><th>BT Rating</th><th>p95 Latency</th><th>Cost / 1k</th><th>Frontier</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <h2>Paired Tests (Holm-Bonferroni corrected)</h2>
  <table>
    <thead><tr><th>Pair</th><th>Delta Acc</th><th>95% CI</th><th>Cohen d</th><th>Holm p</th><th>Verdict</th></tr></thead>
    <tbody>{''.join(pairs_html)}</tbody>
  </table>
</body>
</html>
"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path


def save_json_report(report: Dict[str, object], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
