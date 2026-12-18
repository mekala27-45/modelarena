"""Bradley-Terry pairwise MLE rating, position-bias audit, and Pareto dominance."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


def bradley_terry_ratings(
    models: Sequence[str],
    matches: Iterable[Tuple[str, str, str]],
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    smoothing: float = 0.5,
) -> Dict[str, float]:
    """Fit Bradley-Terry abilities via MM updates and map them to Elo-like scale (base 1500)."""
    model_list = list(models)
    n = len(model_list)
    if n == 0:
        return {}

    idx = {m: i for i, m in enumerate(model_list)}
    wins = [[0.0] * n for _ in range(n)]
    games = [[0.0] * n for _ in range(n)]

    for model_a, model_b, winner in matches:
        ia, ib = idx[model_a], idx[model_b]
        if winner == "a":
            wins[ia][ib] += 1.0
        elif winner == "b":
            wins[ib][ia] += 1.0
        else:
            wins[ia][ib] += 0.5
            wins[ib][ia] += 0.5
        games[ia][ib] += 1.0
        games[ib][ia] += 1.0

    # Light symmetric pseudo-counts keep disconnected pairs finite.
    for i in range(n):
        for j in range(n):
            if i != j:
                wins[i][j] += smoothing
                games[i][j] += 2.0 * smoothing

    scores = [1.0] * n
    for _ in range(max_iter):
        updated = [1.0] * n
        for i in range(n):
            w_i = sum(wins[i][j] for j in range(n) if j != i)
            denom = 0.0
            for j in range(n):
                if j == i:
                    continue
                denom += games[i][j] / (scores[i] + scores[j])
            updated[i] = w_i / max(denom, 1e-12)

        # Geometric mean normalization keeps scale invariant.
        log_mean = sum(math.log(s) for s in updated) / n
        scale = math.exp(log_mean)
        updated = [s / scale for s in updated]

        diff = max(abs(a - b) for a, b in zip(scores, updated))
        scores = updated
        if diff < tol:
            break

    return {
        model_list[i]: round(1500.0 + 400.0 * math.log10(max(scores[i], 1e-12)), 2)
        for i in range(n)
    }


def position_bias_audit(matches: Iterable[Tuple[str, str, str]]) -> Dict[str, float]:
    """Measure slot-A win rate across non-tie pairwise votes to flag judge position bias."""
    a_wins = 0
    b_wins = 0
    ties = 0
    for _, _, winner in matches:
        if winner == "a":
            a_wins += 1
        elif winner == "b":
            b_wins += 1
        else:
            ties += 1
    decisive = a_wins + b_wins
    a_share = (a_wins / decisive) if decisive else 0.5
    return {
        "slot_a_wins": a_wins,
        "slot_b_wins": b_wins,
        "ties": ties,
        "slot_a_win_rate": round(a_share, 4),
        "skew_from_balanced": round(abs(a_share - 0.5), 4),
    }


def pareto_frontier(rows: Sequence[Mapping[str, float | str]]) -> List[str]:
    """Return model names not dominated on (higher quality, lower cost_per_1k, lower p95_ms)."""
    frontier: List[str] = []
    for candidate in rows:
        name_c = str(candidate["model"])
        q_c = float(candidate["quality"])
        cost_c = float(candidate["cost_per_1k"])
        lat_c = float(candidate["p95_ms"])
        dominated = False
        for other in rows:
            if other["model"] == name_c:
                continue
            q_o = float(other["quality"])
            cost_o = float(other["cost_per_1k"])
            lat_o = float(other["p95_ms"])
            at_least_as_good = q_o >= q_c and cost_o <= cost_c and lat_o <= lat_c
            strictly_better = q_o > q_c or cost_o < cost_c or lat_o < lat_c
            if at_least_as_good and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(name_c)
    return frontier
