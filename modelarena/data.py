"""Deterministic synthetic offline evaluation dataset generator."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModelPrediction:
    prob: float
    pred: int
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True)
class ArenaDataset:
    query_ids: List[str]
    y_true: List[int]
    slices: List[str]
    predictions: Dict[str, List[ModelPrediction]]
    pairwise_matches: List[Tuple[str, str, str]]
    cluster_ids: List[str] | None = None


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def generate_synthetic_dataset(n_queries: int = 600, seed: int = 20261219) -> ArenaDataset:
    """Create 4 realistic model profiles over shared queries with slice skew and cost trade-offs."""
    rng = random.Random(seed)
    query_ids = [f"q-{i:04d}" for i in range(n_queries)]
    slices: List[str] = []
    y_true: List[int] = []
    difficulties: List[float] = []

    for _ in range(n_queries):
        r = rng.random()
        if r < 0.45:
            slices.append("easy")
            difficulties.append(0.35)
        elif r < 0.80:
            slices.append("medium")
            difficulties.append(1.0)
        else:
            slices.append("hard")
            difficulties.append(1.85)
        y_true.append(1 if rng.random() < 0.5 else 0)

    # (base_skill, hard_penalty, overconfidence_temp, base_lat_ms, cost_per_1k)
    profiles = {
        "frontier-v2": (2.35, 0.20, 1.00, 420.0, 2.80),
        "calibrated-mid": (2.05, 0.15, 0.96, 165.0, 0.70),
        "overconf-fast": (1.80, 0.95, 2.15, 78.0, 0.22),
        "legacy-base": (1.25, 0.55, 1.25, 210.0, 0.95),
    }

    predictions: Dict[str, List[ModelPrediction]] = {name: [] for name in profiles}
    for i in range(n_queries):
        label = y_true[i]
        sign = 1.0 if label == 1 else -1.0
        diff = difficulties[i]
        is_hard = slices[i] == "hard"
        for name, (skill, hard_pen, temp, base_lat, cost_1k) in profiles.items():
            eff = skill - (hard_pen if is_hard else 0.0)
            logit = sign * (eff / diff) + rng.gauss(0.0, 1.05)
            prob = _sigmoid(logit * temp)
            pred = 1 if prob >= 0.5 else 0
            lat = max(12.0, rng.gauss(base_lat, base_lat * 0.14))
            cost = (cost_1k / 1000.0) * rng.uniform(0.92, 1.08)
            predictions[name].append(
                ModelPrediction(prob=prob, pred=pred, latency_ms=lat, cost_usd=cost)
            )

    # Pairwise arena votes comparing models per query with randomized slot order.
    names = list(profiles.keys())
    pairwise_matches: List[Tuple[str, str, str]] = []
    for i in range(n_queries):
        label = y_true[i]
        for a_idx in range(len(names)):
            for b_idx in range(a_idx + 1, len(names)):
                m1, m2 = names[a_idx], names[b_idx]
                if rng.random() < 0.5:
                    m_a, m_b = m1, m2
                else:
                    m_a, m_b = m2, m1
                p_a = predictions[m_a][i]
                p_b = predictions[m_b][i]
                loss_a = (p_a.prob - label) ** 2
                loss_b = (p_b.prob - label) ** 2
                if abs(loss_a - loss_b) < 0.04:
                    winner = "tie"
                elif loss_a < loss_b:
                    winner = "a"
                else:
                    winner = "b"
                pairwise_matches.append((m_a, m_b, winner))

    return ArenaDataset(
        query_ids=query_ids,
        y_true=y_true,
        slices=slices,
        predictions=predictions,
        pairwise_matches=pairwise_matches,
    )
