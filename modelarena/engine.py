"""Offline model comparison engine and static HTML/JSON report builder."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Dict, List

from .data import ArenaDataset
from .metrics import (
    accuracy,
    brier_score,
    cluster_members,
    expected_calibration_error,
    holm_bonferroni,
    log_loss,
    macro_f1,
    paired_bootstrap_ci,
    paired_cohens_d,
    paired_randomization_pvalue,
    percentile,
)
from .ranking import bradley_terry_ratings, pareto_frontier, position_bias_audit


def outcome_counts(scores_a, scores_b, slices):
    """Count aligned correctness transitions without reserving a slice name."""
    def empty():
        return dict(both_correct=0, a_only=0, b_only=0, both_wrong=0)

    total = empty()
    groups = {}
    keys = {(1, 1): "both_correct", (1, 0): "a_only", (0, 1): "b_only", (0, 0): "both_wrong"}
    for a, b, name in zip(scores_a, scores_b, slices, strict=True):
        if name not in groups:
            groups[name] = empty()
        key = keys[a, b]
        total[key] += 1
        groups[name][key] += 1
    return {"overall": total, "slices": groups}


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
    n = len(dataset.query_ids)
    if n == 0 or len(set(dataset.query_ids)) != n or len(models) < 2:
        raise ValueError("expected unique queries and at least two models")
    if any(len(v) != n for v in [dataset.y_true, dataset.slices, *dataset.predictions.values()]):
        raise ValueError("each query must have one label, slice and prediction per model")
    if n_resamples < 1 or not 0 < alpha < 1:
        raise ValueError("expected positive resamples and 0 < alpha < 1")
    if not 0 <= regression_drop_limit <= 1:
        raise ValueError("expected a regression drop limit from 0 to 1")
    clusters = dataset.cluster_ids
    metadata = {}
    if clusters is not None:
        sizes = [len(group) for group in cluster_members(clusters, n)]
        metadata["resampling"] = {
            "unit": "cluster", "n_clusters": len(sizes), "largest_cluster": max(sizes)
        }
    votes = dataset.pairwise_matches
    bt_scores = bradley_terry_ratings(models, votes) if votes else {}
    bias = position_bias_audit(votes) if votes else None
    indices: dict[str, list[int]] = {}
    for i, name in enumerate(dataset.slices):
        indices.setdefault(name, []).append(i)
    unique_slices = sorted(indices)
    slice_counts = {}
    objectives = []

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
        slice_counts[model] = {}
        for sl in unique_slices:
            count = sum(correct_vec[i] for i in indices[sl])
            slice_counts[model][sl] = count
            slice_acc[sl] = round(count / len(indices[sl]), 4)

        acc = accuracy(dataset.y_true, y_pred)
        latency = percentile(lats, 95)
        try:
            cost = math.fsum(x / n for x in costs) * 1000
        except OverflowError as exc:
            raise ValueError("cost exceeds the reporting range") from exc
        if not math.isfinite(cost) or not math.isfinite(latency):
            raise ValueError("latency or cost exceeds the reporting range")
        objectives.append(dict(model=model, quality=acc, p95_ms=latency, cost_per_1k=cost))
        leaderboard.append(
            {
                "model": model,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1(dataset.y_true, y_pred), 4),
                "brier": round(brier_score(dataset.y_true, probs), 4),
                "log_loss": round(log_loss(dataset.y_true, probs), 4),
                "ece": round(expected_calibration_error(dataset.y_true, probs), 4),
                "bt_rating": bt_scores.get(model),
                "p95_ms": round(latency, 2),
                "cost_per_1k": round(cost, 4),
                "quality": round(acc, 4),
                "slice_accuracy": slice_acc,
            }
        )

    # Compare full precision before rounding the numbers for display.
    quality = {row["model"]: row["quality"] for row in objectives}
    leaderboard.sort(key=lambda r: -bt_scores[r["model"]] if votes else -quality[r["model"]])
    frontier = set(pareto_frontier(objectives))
    for row in leaderboard:
        row["pareto_optimal"] = row["model"] in frontier

    raw_pvals: dict[tuple[str, str], float] = {}
    pair_rows: List[Dict[str, object]] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i], models[j]
            sa, sb = per_item_correct[ma], per_item_correct[mb]
            delta, ci_lo, ci_hi = paired_bootstrap_ci(
                sa, sb, n_resamples=n_resamples, alpha=alpha, seed=seed + i * 31 + j,
                cluster_ids=clusters,
            )
            pval = paired_randomization_pvalue(
                sa, sb, n_resamples=n_resamples, seed=seed + i * 31 + j, cluster_ids=clusters,
            )
            d = paired_cohens_d(sa, sb)
            raw_pvals[ma, mb] = pval
            pair_rows.append(
                {
                    "pair": f"{ma} vs {mb}",
                    "model_a": ma,
                    "model_b": mb,
                    "delta_acc": round(delta, 4),
                    "ci": [round(ci_lo, 4), round(ci_hi, 4)],
                    "outcomes": outcome_counts(sa, sb, dataset.slices),
                    "cohens_d": round(d, 3),
                    "raw_p": round(pval, 5),
                }
            )

    adj_pvals = holm_bonferroni(raw_pvals)
    for row in pair_rows:
        if alpha == 0.05:
            row["ci_95"] = row["ci"]  # Keep the original default report field.
        adj_p = adj_pvals[row["model_a"], row["model_b"]]
        row["holm_p"] = round(adj_p, 5)
        if adj_p < alpha:
            counts = row["outcomes"]["overall"]
            winner = row["model_a"] if counts["a_only"] > counts["b_only"] else row["model_b"]
            row["verdict"] = f"{winner} wins"
        else:
            row["verdict"] = "inconclusive"

    # Measure slice accuracy against the most accurate model, even if votes disagree.
    leader = max(quality, key=quality.get)
    slice_regressions: List[Dict[str, object]] = []
    for row in leaderboard:
        name = row["model"]
        if name == leader:
            continue
        for sl in unique_slices:
            size = len(indices[sl])
            best, current = slice_counts[leader][sl], slice_counts[name][sl]
            drop = (best - current) / size
            if drop >= regression_drop_limit:
                slice_regressions.append(
                    {
                        "model": row["model"],
                        "slice": sl,
                        "leader": leader,
                        "size": size,
                        "leader_acc": round(best / size, 4),
                        "model_acc": round(current / size, 4),
                        "drop": round(drop, 4),
                    }
                )

    return {
        **metadata,
        "n_queries": len(dataset.query_ids),
        "n_resamples": n_resamples,
        "alpha": alpha,
        "accuracy_leader": leader,
        "regression_drop_limit": regression_drop_limit,
        "slice_sizes": {sl: len(indices[sl]) for sl in unique_slices},
        "pareto_optimal_models": sorted(frontier),
        "position_bias": bias,
        "leaderboard": leaderboard,
        "pairwise_tests": pair_rows,
        "slice_regressions": slice_regressions,
    }


def render_html_report(report: Dict[str, object], output_path: str | Path) -> Path:
    """Embed only aggregate data. User-provided labels stay text in the browser."""
    payload = json.dumps(report, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    sampling_note = ""
    if sampling := report.get("resampling"):
        largest = sampling["largest_cluster"]
        noun = "query" if largest == 1 else "queries"
        sampling_note = (
            '<p class="hint" id="sampling">'
            f'{sampling["n_clusters"]:,} clusters. The largest contains {largest:,} {noun}. '
            'Each query has equal weight. The bootstrap draws whole clusters and the '
            'sign-flip test uses one sign per cluster. With few clusters, interpret results cautiously.</p>'
        )
    template = template.replace("<!--SAMPLING-->", sampling_note)
    # Keep the pair table readable when local scripts are disabled.
    lines = []
    for pair in report["pairwise_tests"]:
        lo, hi = pair["ci"]
        fields = [
            pair["model_a"], pair["model_b"], f"{pair['delta_acc']:+.4f}",
            f"[{lo:+.4f}, {hi:+.4f}]", f"{pair['cohens_d']:+.3f}",
            f"{pair['raw_p']:.5f}", f"{pair['holm_p']:.5f}", pair["verdict"],
        ]
        cells = "".join(f"<td>{html.escape(str(x))}</td>" for x in fields)
        lines.append(f"<tr>{cells}</tr>")
    doc = template.replace("<!--PAIR_ROWS-->", "".join(lines)).replace("<!--ARENA_DATA-->", payload)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path


def save_json_report(report: Dict[str, object], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return path
