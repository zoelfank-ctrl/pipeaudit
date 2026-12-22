# PipeAudit usage guide

## 1. Auditing a script

A script is any Python file that:

1. produces training/evaluation data and a model,
2. reports a metric with a `sklearn.metrics` function (`roc_auc_score`, `accuracy_score`, `f1_score`, `r2_score`, `mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error`, `precision_score`, `recall_score`),
3. optionally reads `PIPE_AUDIT_SEED` from the environment to vary the data split/model seed across replays.

```python
SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
```

Run `pipeaudit scan pipeline.py` first. It combines the static pass with one instrumented run (`--seed 0`) and prints confirmed defects. A JSON report is written with `--json scan.json`; its structure is:

```json
{
  "tool": {"name": "PipeAudit", "version": "0.1.0"},
  "script": "C:/.../pipeline.py",
  "static": {
    "split_style": "index",
    "candidates": [{"operator": "SelectKBest", "method": "fit", "family": "full_data_feature_selection",
                    "severity": "high", "line": 55, "repairable": true, "arg_sources": ["X", "y"]}],
    "uncovered": [],
    "evaluation_sites": [{"line": 60, "metric_func": "roc_auc_score", "y_true_state": "TEST"}]
  },
  "runtime": {
    "executed": true, "seed": 0, "metric": "roc_auc", "metric_value": 0.787037,
    "defects": [{"id": "D1", "operator": "SelectKBest", "line": 55, "family": "full_data_feature_selection",
                 "severity": "high", "n_fit_rows": 120, "n_eval_rows_touched": 36,
                 "source": "runtime+static", "auto_repair_available": true}]
  },
  "summary": {"confirmed_defects": 1, "highest_severity": "high", ...}
}
```

A static candidate that is not confirmed by the runtime run is listed under
`runtime.unconfirmed_static_candidates` and is **not** counted as a defect. A
runtime event without a matching static candidate is labelled `runtime_only`
(e.g. duplicated rows built with operations the front end does not model, or a
leak hidden inside a helper function).

For a pipeline built with `make_pipeline(...)` or `Pipeline(steps=[...])`, a
leaking `pipeline.fit(X, y)` yields **one candidate per step that can leak**
(operator = step class, line = the `pipeline.fit` line, all repairable when the
fitted rows are the plain full data set). Steps outside the registry are listed
in `static.uncovered` and reported at runtime under `unregistered_operator`.

### CI gate

`--fail-on high` (or `medium`/`low`) returns exit code 1 when at least one
confirmed defect reaches that severity. Typical workflow:

```yaml
- run: pipeaudit scan my_pipeline.py --json pipeaudit_scan.json --fail-on high
```

## 2. Quantifying and attributing

```
pipeaudit quantify pipeline.py --metric roc_auc --seeds 0-9 --json report.json
```

For every seed the tool runs the script once as-is (`S(π)`) and once per
defect/subset with evaluation rows removed from the fixed operators' fit calls.
Definitions:

- `Δ(o) = S(π) − S(π₋ₒ)`: inflation attributed to operator `o` when it is the
  only defect fixed (reported in `defects[i].counterfactual_delta`).
- `clean_all_fixed`: metric when every confirmed defect is fixed.
- `inflation_total`: `S(π) − S(π₋all)`, seed-wise mean/median/range.
- `attribution.sequential`: per-seed incremental inflation removed by fixing
  defects one at a time in execution order; sums to `inflation_total`.
- `attribution.shapley`: exact Shapley values over all `2^k` subsets, where the
  characteristic function is `v(T) = S(π) − S(π₋T)` (inflation removed by
  fixing subset `T`); sums to `inflation_total` (when all subsets are defined).
  Disabled above `--shapley-max` defects (default 6).

Each summary has `count`, `mean`, `median`, `min`, `max`, `std`. If a
counterfactual leaves no training rows, that replay is counted as undefined
and excluded (`count` < number of seeds).

## 3. Repairing

```
pipeaudit repair pipeline.py --out repaired.py --seeds 0-3
```

The repair works on the recorded byte offsets of the fit arguments. Two split
styles are supported:

| Split in the script | Leaking call | Patched call |
|---|---|---|
| `tr, te = split(y, seed)` with `X[tr]` style indexing | `SelectKBest(...).fit(X, y)` | `SelectKBest(...).fit(X[tr], y[tr])` |
| `X_train, X_test, y_train, y_test = train_test_split(X, y)` | `StandardScaler().fit(X)` | `StandardScaler().fit(X_train)` |
| `train_test_split(X, y)` | `pipeline.fit(X, y)` | `pipeline.fit(X_train, y_train)` |

Repairs are emitted only for families whose fitted row set is the plain full
data set (`full_data_feature_selection`, `full_data_scaling`,
`full_data_decomposition`, `full_data_imputation`, `target_encoding`,
`full_data_model_fit`). For a leaking `pipeline.fit(...)` the patch replaces the
arguments as a whole, so every step is fixed at once. Duplicated / resampled row
sets (`duplicate_rows`, e.g. self-replication before the split or copied test
rows) are quantified but reported as `no auto-repair`.

Verification (on by default) runs the patched script under the ledger for the
requested seeds and compares its metric with the counterfactual clean value
from the original script. `verified` is true when no fit event is contaminated
and `|residual| <= 1e-6`.

## 4. Python API

```python
from pipeaudit.frontend import scan_script
from pipeaudit.ledger import run_script
from pipeaudit.counterfactual import quantify_script
from pipeaudit.repair import repair_script

scan = scan_script("examples/highdim_leak.py")
run = run_script("examples/highdim_leak.py", seed=0, metric="roc_auc", strict=True)
print([(e.operator, e.contaminated, e.eval_rows_touched) for e in run.events])
rep = quantify_script("examples/highdim_leak.py", metric="roc_auc", seeds=[0, 1])
fixed = repair_script("examples/highdim_leak.py", out="repaired.py", seeds=[0, 1])
```

`run_script` accepts `filter_ops={op_key: {"mode": "id", "ids": [...]}}` or
`{"mode": "hash", "hashes": [...]}` to build custom counterfactuals.
`op_key` is `(operator, file, line)`.

## 5. Extending the operator registry

```python
from pipeaudit.semantics import register_operator

register_operator("MyScaler", "my_package.preprocessing", "full_data_scaling")
```

After registration the front end will resolve `MyScaler(...).fit(...)` and the
ledger will patch its `fit`/`transform`/`predict` methods at the next run.
Choose an existing family string or `None` for a row-wise statistics-free
transformer.

## 6. LeakBench S stratum

From the repository root (`PipeAudit/`):

```bash
python -m benchmark.leakbench generate --out benchmark
python -m benchmark.leakbench run --cases benchmark --seeds 0-2 --workers 4 \
    --out benchmark/results/s_layer.json --md benchmark/results/s_layer_summary.md
```

`generate` writes 400 cases (20 data sets × 20 injection patterns), each with
`leaky.py` and `clean.py`, plus `manifest.jsonl` and `generation.json`. `run`
scans and quantifies each leaky case, runs each clean control over the same
seeds, and writes a JSON file (`per_case`, `detection`, `magnitude`) and a
Markdown summary. `--dataset` / `--pattern` filter a subset; `--limit N` caps
the number of cases; `--generate` regenerates before running. See
`benchmark/README.md` for the schema and the measured numbers.

```python
from benchmark.leakbench import catalog, generator, runner

generator.generate("benchmark", patterns=["pipeline_fit_full"])
summary = runner.run_benchmark("benchmark", seeds=(0,), workers=1, verbose=False)
print(summary["detection"]["defect_level"])
```

## 7. LeakBench R stratum prescreen (pilot)

From the repository root (`PipeAudit/`), with network access for the first two
steps:

```bash
python -m benchmark.r_prescreen.collect          # GitHub search -> candidates.json
python -m benchmark.r_prescreen.fetch --workers 8  # pinned tarballs -> repos.jsonl + scratch src/
python -m benchmark.r_prescreen.select           # static screen -> scripts.json
python -m benchmark.r_prescreen.run_repos --workers 4  # audit -> run_results.json
python -m benchmark.r_prescreen.summarize        # -> benchmark/results/r_prescreen_summary.{md,json}
```

Snapshots are extracted outside the repository (`PA_R_PRESCREEN_DIR`, default
`%TEMP%/pa_r_prescreen`). `run_repos.py` resumes from `run_results.json`,
`--only <substring>` re-audits a subset, `--limit N` caps the number of
scripts. Manual verdicts live in `benchmark/r_prescreen/adjudication.json`;
`summarize.py` joins them with `run_results.json` so the report and the JSON
digest always agree. See `benchmark/r_prescreen/README.md` for the sampling
frame, the funnel, the verdict taxonomy and the limitations.
