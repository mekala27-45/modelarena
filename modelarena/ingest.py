"""Import one prediction per query and model. The input supplies no judge votes."""

import csv
import math
from typing import TextIO

from .data import ArenaDataset, ModelPrediction

COLUMNS = ("query_id", "slice", "label", "model", "prob", "latency_ms", "cost_usd")


def _number(value: str, field: str, line: int) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"line {line}: invalid {field}") from exc
    if not math.isfinite(number) or number < 0 or (field == "prob" and number > 1):
        raise ValueError(f"line {line}: out of range {field}")
    return number


def read_predictions(stream: TextIO) -> ArenaDataset:
    """Validate a complete prediction matrix and align it in canonical ID order."""
    reader = csv.DictReader(stream, strict=True)
    metadata: dict[str, tuple[int, str]] = {}
    clusters: dict[str, str] = {}
    grid: dict[str, dict[str, ModelPrediction]] = {}
    models: set[str] = set()
    try:
        header = [key.strip() for key in reader.fieldnames or []]
        required = set(COLUMNS)
        if len(header) != len(set(header)) or set(header) not in (required, required | {"cluster_id"}):
            raise ValueError(f"expected these columns once each: {', '.join(COLUMNS)} (optional cluster_id)")
        reader.fieldnames = header
        for row in reader:
            line = reader.line_num
            if None in row or None in row.values():
                raise ValueError(f"line {line}: wrong number of columns")
            qid, group, model = (row[k].strip() for k in ("query_id", "slice", "model"))
            if not all((qid, group, model)):
                raise ValueError(f"line {line}: blank query_id, slice or model")
            label = row["label"].strip()
            if label not in ("0", "1"):
                raise ValueError(f"line {line}: label must be 0 or 1")
            if metadata.setdefault(qid, (int(label), group)) != (int(label), group):
                raise ValueError(f"line {line}: conflicting label or slice for {qid!r}")
            if "cluster_id" in row:
                cluster = row["cluster_id"].strip()
                if not cluster:
                    raise ValueError(f"line {line}: blank cluster_id")
                if clusters.setdefault(qid, cluster) != cluster:
                    raise ValueError(f"line {line}: conflicting cluster_id for {qid!r}")
            predictions = grid.setdefault(qid, {})
            if model in predictions:
                raise ValueError(f"line {line}: duplicate prediction for {qid!r}, {model!r}")
            prob, latency, cost = (_number(row[k], k, line) for k in COLUMNS[4:])
            predictions[model] = ModelPrediction(prob, int(prob >= 0.5), latency, cost)
            models.add(model)
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.reader.line_num}: {exc}") from exc

    if len(models) < 2:
        raise ValueError("expected at least two models")
    names, ids = sorted(models), sorted(metadata)
    for qid in ids:
        if missing := models.difference(grid[qid]):
            raise ValueError(f"incomplete query {qid!r}, missing {sorted(missing)!r}")
    if clusters and len(set(clusters.values())) < 2:
        raise ValueError("expected at least two clusters")
    return ArenaDataset(
        query_ids=ids,
        y_true=[metadata[q][0] for q in ids],
        slices=[metadata[q][1] for q in ids],
        predictions={m: [grid[q][m] for q in ids] for m in names},
        pairwise_matches=[],
        cluster_ids=[clusters[q] for q in ids] if clusters else None,
    )
