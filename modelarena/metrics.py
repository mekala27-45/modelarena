"""Classification, calibration, paired hypothesis testing, and multiple-testing correction."""

from __future__ import annotations

import math
import random
from typing import Dict, Hashable, List, Sequence, Tuple, TypeVar

K = TypeVar("K", bound=Hashable)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    f1s: List[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return mean(f1s)


def brier_score(y_true: Sequence[int], probs: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    return mean([(p - float(t)) ** 2 for t, p in zip(y_true, probs)])


def log_loss(y_true: Sequence[int], probs: Sequence[float], eps: float = 1e-12) -> float:
    if not y_true:
        return 0.0
    losses = []
    for t, p in zip(y_true, probs):
        pc = min(1.0 - eps, max(eps, p))
        losses.append(-(t * math.log(pc) + (1 - t) * math.log(1.0 - pc)))
    return mean(losses)


def expected_calibration_error(
    y_true: Sequence[int], probs: Sequence[float], bins: int = 10
) -> float:
    if not y_true:
        return 0.0
    n = len(y_true)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        bucket = [
            (t, p)
            for t, p in zip(y_true, probs)
            if (lo <= p < hi) or (b == bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        acc_b = mean([float(t) for t, _ in bucket])
        conf_b = mean([p for _, p in bucket])
        ece += (len(bucket) / n) * abs(acc_b - conf_b)
    return ece


def cluster_members(cluster_ids: Sequence[str], n: int) -> list[list[int]]:
    """Keep first-seen order so renaming a cluster does not change a seeded draw."""
    if isinstance(cluster_ids, (str, bytes)) or len(cluster_ids) != n:
        raise ValueError("expected one cluster_id per query")
    groups: dict[str, list[int]] = {}
    for i, label in enumerate(cluster_ids):
        if not isinstance(label, str) or not label.strip():
            raise ValueError("expected a nonblank cluster_id")
        groups.setdefault(label.strip(), []).append(i)
    if len(groups) < 2:
        raise ValueError("expected at least two clusters")
    return list(groups.values())


def _cluster_totals(diffs: Sequence[float], cluster_ids: Sequence[str]) -> list[tuple[float, int]]:
    return [
        (sum(diffs[i] for i in group), len(group))
        for group in cluster_members(cluster_ids, len(diffs))
    ]


def _check_resamples(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n_resamples must be a positive integer")


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    cluster_ids: Sequence[str] | None = None,
) -> Tuple[float, float, float]:
    """Bootstrap whole units, weighting the observed and resampled deltas by query."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    _check_resamples(n_resamples)
    if len(scores_a) != len(scores_b):
        raise ValueError("Paired arrays must have equal length.")
    n = len(scores_a)
    if n == 0 and cluster_ids is None:
        return 0.0, 0.0, 0.0

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    groups = _cluster_totals(diffs, cluster_ids) if cluster_ids is not None else None
    obs = mean(diffs)
    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_resamples):
        total = 0.0
        if groups is None:
            for _ in range(n):
                total += diffs[rng.randrange(n)]
            count = n
        else:
            count = 0
            for _ in range(len(groups)):
                subtotal, size = groups[rng.randrange(len(groups))]
                total += subtotal
                count += size
        boot_means.append(total / count)

    lo = percentile(boot_means, 100.0 * (alpha / 2.0))
    hi = percentile(boot_means, 100.0 * (1.0 - alpha / 2.0))
    return obs, lo, hi


def paired_randomization_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    cluster_ids: Sequence[str] | None = None,
) -> float:
    """Two-sided paired test with one random sign per independent unit."""
    _check_resamples(n_resamples)
    if len(scores_a) != len(scores_b):
        raise ValueError("Paired arrays must have equal length.")
    n = len(scores_a)
    if n == 0 and cluster_ids is None:
        return 1.0

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    units = diffs if cluster_ids is None else [s for s, _ in _cluster_totals(diffs, cluster_ids)]
    # Compare sums: every permutation has the same query count. A fixed
    # absolute tolerance makes every draw extreme for small score units.
    obs = abs(math.fsum(units))
    if obs == 0.0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        magnitude = abs(math.fsum(d if rng.random() < 0.5 else -d for d in units))
        if magnitude >= obs or math.isclose(magnitude, obs, rel_tol=1e-12, abs_tol=0.0):
            extreme += 1
    return (extreme + 1) / (n_resamples + 1)


def paired_cohens_d(scores_a: Sequence[float], scores_b: Sequence[float]) -> float:
    if len(scores_a) != len(scores_b) or len(scores_a) < 2:
        return 0.0
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    m = mean(diffs)
    var = sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1)
    std = math.sqrt(var)
    return (m / std) if std > 1e-12 else 0.0


def holm_bonferroni(pvalues: Dict[K, float]) -> Dict[K, float]:
    """Adjust p-values using the Holm-Bonferroni step-down procedure."""
    if not pvalues:
        return {}
    m = len(pvalues)
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    adjusted: Dict[K, float] = {}
    running_max = 0.0
    for idx, (key, pval) in enumerate(ordered):
        factor = m - idx
        adj = min(1.0, pval * factor)
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted
