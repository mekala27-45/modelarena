# modelarena

Offline model comparison engine with paired bootstrap confidence intervals, Holm-Bonferroni multiple-testing correction, calibration metrics, Bradley-Terry pairwise ratings, position-bias checks, and Pareto dominance filtering. Zero external dependencies.

## What it measures

- **Classification and calibration**: Accuracy, macro-F1, Brier score, log loss, and Expected Calibration Error (ECE).
- **Paired significance**: Paired bootstrap 95% confidence intervals, two-sided sign-flip randomization p-values, paired Cohen d, and Holm-Bonferroni step-down adjustment across all model pairs.
- **Pairwise preference ranking**: Bradley-Terry MLE ratings via iterative MM updates mapped to an Elo-like scale (base 1500), plus slot-A win rate skew audit for position bias.
- **Multi-objective trade-offs**: Pareto frontier over quality (accuracy), p95 latency, and cost per 1,000 requests.
- **Slice regression checks**: Flags models that trail the top model on difficult slices (`hard`, `medium`, `easy`) by a configurable margin.

## Quick start

Run tests:

```bash
python3 -m unittest discover -s tests -v
```

Run the deterministic offline benchmark (writes `reports/arena_report.json` and `reports/arena_report.html`):

```bash
python3 -m modelarena.cli benchmark --queries 600 --resamples 2000
```

## Measured synthetic benchmark

Executed on Python 3 inside Linux sandbox (`600` queries, `2,000` bootstrap resamples, `alpha = 0.05`, runtime `1,756.59 ms`):

| Model | Accuracy | Brier | ECE | BT Rating | p95 Latency | Cost / 1k | Frontier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `overconf-fast` | `0.9317` | `0.0506` | `0.0226` | `1517.15` | `94.95 ms` | `$0.2199` | Pareto |
| `frontier-v2` | `0.9600` | `0.0343` | `0.0499` | `1514.82` | `512.52 ms` | `$2.8099` | Dominated |
| `calibrated-mid` | `0.9650` | `0.0360` | `0.0743` | `1502.20` | `202.97 ms` | `$0.7007` | Pareto |
| `legacy-base` | `0.9133` | `0.0668` | `0.0513` | `1465.83` | `258.01 ms` | `$0.9488` | Dominated |

Key statistical check from the same run:

- `frontier-v2 vs overconf-fast`: `raw_p = 0.02849`, `holm_p = 0.08546` (`statistical tie` after multiple-testing correction).
- `calibrated-mid vs overconf-fast`: `delta = +0.0333`, 95% CI `[+0.0083, +0.0583]`, `holm_p = 0.03198` (`calibrated-mid wins`).
- Position bias check: `slot_a_win_rate = 0.4745`, `skew_from_balanced = 0.0255`.
- Note: All benchmark data is synthetic and generated deterministically inside `modelarena/data.py`.

## Repository layout

- `modelarena/metrics.py` — accuracy, macro-F1, Brier, log loss, ECE, paired bootstrap CI, randomization test, Cohen d, Holm-Bonferroni
- `modelarena/ranking.py` — Bradley-Terry MLE, position-bias audit, Pareto frontier
- `modelarena/data.py` — deterministic synthetic dataset generator
- `modelarena/engine.py` — evaluation runner, slice regression audit, JSON and static HTML report builders
- `modelarena/cli.py` — CLI entrypoint (`benchmark`)
- `tests/test_modelarena.py` — unit and end-to-end tests
- `.github/workflows/ci.yml` — automated CI running tests and benchmark
- `Dockerfile` — minimal Python 3.12 container

## License

MIT
