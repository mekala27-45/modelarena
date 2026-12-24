# ModelArena

Should a team switch classifiers if the new one gets two more answers right?

In the [routing example](examples/routing.csv), accuracy rises from 60% to 80%. The candidate fixes four standard cases and misses both priority cases the baseline got right. The aggregate score hides that trade-off.

ModelArena compares binary predictions for the same queries and writes a self-contained HTML report and a JSON file. It uses the Python standard library. All examples and benchmark measurements here use synthetic data.

## Try the routing example

From the repository root, use Python 3.12 or newer.

```sh
python -m modelarena.cli compare examples/routing.csv
```

Open `reports/arena_report.html` locally. Choose a baseline and candidate or use **Swap models**. The report shows the change in accuracy, the paired interval, the decisions that changed and the groups that lost accuracy. The final table keeps each pair in its original order.

| Group | Baseline correct | Candidate correct | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: |
| Standard | 4/8 | 8/8 | 4 | 0 |
| Priority | 2/2 | 0/2 | 0 | 2 |
| **Overall** | **6/10** | **8/10** | **4** | **2** |

These ten cases illustrate the failure mode. The overall test is inconclusive. Group counts describe this sample.

## Compare your own predictions

Use a UTF-8 CSV with these seven required columns in any order. Each row is one prediction.

```csv
query_id,slice,label,model,prob,latency_ms,cost_usd
q1,priority,1,baseline,0.93,101,0.0004
q1,priority,1,candidate,0.26,74,0.0003
```

- Give every query one row per model. Use at least two models. Row order does not matter.
- Keep the same ground truth (`0` or `1`) and group (`slice`) across models for a query. Use a single group name if you do not need breakdowns.
- Supply the probability of class 1. A value of 0.5 or higher predicts class 1. Latency and USD cost are per request and must be finite and nonnegative.
- [The importer](modelarena/ingest.py) trims surrounding whitespace, rejects duplicates and missing pairs, and aligns predictions by query ID before scoring. It never fills in a missing guess.

```sh
python -m modelarena.cli compare predictions.csv --resamples 2000 --html-out reports/run.html --json-out reports/run.json
```

The default paths are `reports/arena_report.html` and `reports/arena_report.json`. Running another comparison replaces those files. Specify separate paths to keep both. Reports contain model and group names and aggregate results. Query IDs and individual probabilities stay out of the reports.

### Keep queries from the same source together

If several queries come from one session or document, add a `cluster_id` column. Use the same nonblank ID for every prediction from that source, across all models. Provide at least two independent sources. A cluster can span multiple reporting slices.

```sh
python -m modelarena.cli compare examples/clustered.csv --html-out reports/clustered.html --json-out reports/clustered.json
```

In [this example](examples/clustered.csv), the candidate fixes eight queries and loses two out of twelve. That is a 50 percentage point gain, but all eight fixes come from one session. With only three sessions the paired test is inconclusive. The report shows the number of clusters and the size of the largest one. It omits the cluster IDs.

Each query still counts equally toward accuracy. For each bootstrap draw, ModelArena samples as many clusters as the input contains, with replacement. It divides the sum of the selected differences by the number of queries drawn, including repeats. The randomization test flips the sign once per cluster, assuming the two models can be swapped within each whole cluster under the null. With few clusters, the test has limited resolution and intervals can be unstable. Cohen's d and slice counts remain query-level descriptions.

## Reproduce the four-model benchmark

```sh
python -m modelarena.cli benchmark --queries 600 --resamples 2000
```

Switching from `overconf-fast` to `calibrated-mid` fixes 38 predictions and loses 18. That adds 20 correct decisions across 600 queries, or 3.33 percentage points. The estimated cost rises from $0.2199 to $0.7007 per thousand requests.

| Model | Accuracy | Brier | ECE | BT Rating | p95 Latency | Cost / 1k | Frontier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `overconf-fast` | `0.9317` | `0.0506` | `0.0226` | `1517.15` | `94.95 ms` | `$0.2199` | Pareto |
| `frontier-v2` | `0.9600` | `0.0343` | `0.0499` | `1514.82` | `512.52 ms` | `$2.8099` | Dominated |
| `calibrated-mid` | `0.9650` | `0.0360` | `0.0743` | `1502.20` | `202.97 ms` | `$0.7007` | Pareto |
| `legacy-base` | `0.9133` | `0.0668` | `0.0513` | `1465.83` | `258.01 ms` | `$0.9488` | Dominated |

The [generator](modelarena/data.py) also simulates pairwise preferences using squared error. The highest Bradley–Terry rating belongs to `overconf-fast`, while `calibrated-mid` has the highest accuracy. The latter gets 95 of 112 hard queries right compared with 82 for the former. CSV inputs provide no preference votes, so their ratings and position audit are null in JSON.

## Read the numbers

- [Paired outcomes](modelarena/engine.py) count both correct, A only, B only and both wrong. JSON uses A minus B. The interactive view uses candidate minus baseline and reverses the interval endpoints when the order changes.
- [Uncertainty](modelarena/metrics.py) uses paired bootstrap intervals and two-sided sign-flip tests. The intervals are unadjusted. The verdict uses the Holm-adjusted p-value across all model pairs. For example, `frontier-v2` against `overconf-fast` goes from 0.02849 to 0.08546 after correction. An inconclusive result does not establish equivalence.
- Group warnings in JSON compare every model to the overall accuracy leader. The default threshold is an eight percentage point loss. The interactive table compares the two selected models directly.
- [The frontier](modelarena/ranking.py) uses unrounded accuracy, p95 latency and mean cost per thousand requests. The report also includes macro F1, Brier score and expected calibration error.

The pipeline holds a complete query-by-model matrix in memory. Resampling work scales with the number of independent units, model pairs and resamples. Without `cluster_id`, each query is treated as an independent unit.

## Inspect two text exports

A response can change while its grade stays fixed. A grade can also flip when the text is identical. The output review pairs JSONL records by item ID, sample and temperature and separates these cases. It also keeps missing and added records visible. Use it before investigating a change in aggregate scores.

```sh
python -m modelarena.drift examples/first.jsonl examples/second.jsonl --include-text
```

Open `reports/changes.html`. Start with invoice-108 to compare the refund window. Choose **Same text, new grade** to find invoice-331. A grade changed despite identical wording. Check the label or grading environment before attributing that change to a model. The synthetic example deliberately reverses the second file.

- Each line must contain a string `item_id` and a string `text`. The optional `sample` and `temperature` default to zero. Supply both explicitly for repeated generations. Duplicate keys are refused. Optional `correct` is boolean and `tokens` is a nonnegative integer. Missing grades remain unknown. Token counts alone do not identify a response edit.
- Only matched keys enter paired counts. A change means exact string inequality. The spacing flag compares the strings after splitting on whitespace. It makes no claim about semantic equivalence. The JSON counts for fixed and lost include grade changes on identical text. The queue labels these separately as **Grade only**. No scores are inferred from text changes.
- Both reports omit response text unless you pass `--include-text`. IDs and line numbers can still be sensitive. The review export includes only identifiers and review marks. Nothing is persisted by the browser unless you save it.
- Use UTF-8 files up to 8 MB and 10,000 records each. Responses can contain up to 32,000 characters. Long comparisons fall back to highlighting both full responses when the product of token sequence lengths exceeds 65,536. Use `--out path/name` to select the output stem. The JSON file contains every pair, including records hidden by the current filter.

## Verify

```sh
python -m unittest discover -s tests -v
```

[CI](.github/workflows/ci.yml) also exercises the routing, clustered and benchmark reports in Chrome at 390 and 1,440 pixels. Playwright is needed only for those [browser checks](checks/browser.py).

## License

MIT
