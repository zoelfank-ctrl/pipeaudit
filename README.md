# PipeAudit

**Localise, quantify and repair data leakage in machine-learning pipelines.**

`PipeAudit` is an open-source Python toolkit for auditing scikit-learn / pandas pipelines. Instead of answering only *“does this pipeline leak?”*, it answers three questions a practitioner actually needs:

1. **Which operator leaks?** — the leaking `fit` call is named with file, line, operator class and the number of evaluation rows it consumed (`pipeaudit scan`).
2. **How much is the reported score inflated?** — each defect is replayed counterfactually and its magnitude is reported with a seed-wise summary; with several defects, sequential and exact Shapley attribution are available (`pipeaudit quantify`).
3. **How do I fix it?** — a minimal executable patch is emitted (e.g. `fit(X, y)` → `fit(X[tr], y[tr])`), written to a new script and verified by replay (`pipeaudit repair`).

```
$ pipeaudit scan examples/highdim_leak.py
PipeAudit v0.1.0 | scan | examples/highdim_leak.py
Static scan: 1 candidate(s), 0 uncovered operator(s), split style=index
Runtime (seed=0, metric=roc_auc=0.787037): 1 confirmed defect(s), 2 clean fit event(s)
  [high] D1 SelectKBest.fit line 55 full_data_feature_selection | fitted rows=120, eval rows touched=36 (runtime+static, repairable)
        SelectKBest.fit is fitted on the full data set (training and evaluation rows); statistics estimated from evaluation rows reach model fitting.
Summary: 1 confirmed defect(s), highest severity: high

$ pipeaudit quantify examples/highdim_leak.py --metric roc_auc --seeds 0-9 --json report.json
PipeAudit v0.1.0 | quantify | examples/highdim_leak.py | metric=roc_auc | seeds=0..9
Baseline roc_auc: mean 0.872332 (median 0.897986, range 0.679012..0.990712, n=10)
Confirmed defects (1):
  [high] D1 SelectKBest.fit examples/highdim_leak.py:55 full_data_feature_selection | fitted rows=120, eval rows touched=36 (repairable)
Counterfactual (refit on training rows only):
  D1 SelectKBest.fit: delta mean 0.137622 (median 0.132893, range 0.0..0.299383, n=10)
All defects fixed (clean reference): mean 0.73471 (n=10)
Total inflation explained: 0.137622 (min 0.0, max 0.299383)
Sequential attribution:
  D1 SelectKBest: mean delta 0.137622

$ pipeaudit repair examples/highdim_leak.py --out repaired.py
Patched script written to: .../repaired.py
  line 55 SelectKBest.fit (full_data_feature_selection): X -> X[tr], y -> y[tr]
--- a/highdim_leak.py
+++ b/highdim_leak.py
@@ -52,7 +52,7 @@
 tr, te = split(y, SEED)
 
 # LEAK: the selector reads y of all rows (including test rows) when fitted
-selector = SelectKBest(f_classif, k=5).fit(X, y)
+selector = SelectKBest(f_classif, k=5).fit(X[tr], y[tr])
 X_selected = selector.transform(X)

Verification: baseline 0.787037 -> repaired 0.635802 (counterfactual clean 0.635802, residual 0.0, contaminated events after=0) -> VERIFIED
```

## Installation

Python 3.10+ with `numpy`, `pandas`, `scikit-learn`, `scipy`.

```bash
# from a clone of this repository
python -m pip install -e .

# or, without installing anything, run from the repository root
python -m pipeaudit scan examples/highdim_leak.py
```

After `pip install -e .` the console command `pipeaudit` is available (if the Python `Scripts/` directory is on `PATH`). The examples in this README use `pipeaudit`; replace it with `python -m pipeaudit` if the console script is not on `PATH`.

## Quick start

```bash
pipeaudit scan examples/highdim_leak.py --json scan.json --fail-on high
pipeaudit quantify examples/highdim_leak.py --metric roc_auc --seeds 0-9 --json report.json
pipeaudit repair examples/highdim_leak.py --out repaired.py
python repaired.py                         # runs standalone; seed=0 roc_auc=0.6358
```

Four illustrative scripts ship in `examples/`:

| Script | What it shows | Audit result (measured) |
|---|---|---|
| `highdim_leak.py` | `SelectKBest` fitted on `X, y` before the split (n=120, p=400) | 1 confirmed defect; baseline 0.872 → clean 0.735 over seeds 0–9; **ΔAUC = +0.138** (median +0.133, range 0.000–0.299); `repair` verified with residual 0.0 |
| `highdim_clean.py` | Same pipeline, selector fitted on training rows only | 0 candidates, 0 confirmed defects |
| `scaler_leak.py` | `StandardScaler` fitted on full breast-cancer data | 1 defect flagged in 5/5 seeds (171 evaluation rows touched), **|ΔAUC| ≤ 0.0003** — flagged but harmless |
| `duplicate_leak.py` | 50% of test rows copied into training (`PIPE_AUDIT_DUP_FRAC` 0.25/0.5/1.0) | 2 defects (selector + classifier, 18 duplicated rows); over seeds 0–9 total inflation **+0.114 AUC**; Shapley splits it into 0.086 (selector) + 0.016 (classifier) for seed 0 |

The `highdim_leak.py` numbers reproduce the controlled pilot reported in the accompanying SoftwareX manuscript: clean ROC-AUC 0.735, observed 0.872, mean Δ = +0.138 (median +0.133, range 0.000–0.299) over ten seeds. The duplicate example reproduces the pilot's `dup=0.50` setting (clean 0.735, total inflation +0.114, range −0.012 to +0.296).

### Repository-style regression examples

Six scripts in `examples/repo_style/` cover the patterns that occur most often in real repositories: a `make_pipeline` call, a `Pipeline(steps=[...])` call, a three-step `SelectKBest` pipeline, the clean counterpart, and two pandas scripts (a bare frame and a frame fed to a pipeline) whose rows have no tags.

| Script | What it shows | Audit result (measured, seed 0) |
|---|---|---|
| `pipeline_make_leak.py` | `make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)` after a split | 2 static candidates, 2 confirmed defects (both at the `pipeline.fit` line, 171 evaluation rows touched), `repair` rewrites to `pipeline.fit(X_train, y_train)` and is VERIFIED |
| `pipeline_steps_leak.py` | Same leak written as `Pipeline(steps=[("scaler", ...), ("clf", ...)])` | 2 static candidates, 2 confirmed defects, `repair` VERIFIED |
| `pipeline_selectk_leak.py` | `make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression())` on n=180, p=40 | 3 candidates, 3 confirmed defects; baseline 0.8738 → repaired 0.8683, residual 0.0 |
| `pipeline_clean.py` | `pipeline.fit(X_train, y_train)` | 0 candidates, 0 confirmed defects |
| `pandas_scaler_leak.py` | `load_breast_cancer(as_frame=True)`, `StandardScaler().fit(X)` on a DataFrame | 1 static candidate, **1 runtime-only-confirmed defect in hash mode** (171 evaluation rows touched); ΔAUC ≈ +0.0001, `repair` VERIFIED |
| `pandas_pipeline_leak.py` | DataFrame fed to a leaking `make_pipeline(...).fit(X, y)` | 2 static candidates, 2 confirmed defects in hash mode, `repair` VERIFIED |

### LeakBench S stratum

`benchmark/leakbench` ships the controlled synthetic stratum (S) of LeakBench: 20 data sets × 20 injection patterns = **400 runnable cases**, each with a leaky script, a clean control script, the expected defects and a magnitude reference taken from the clean script.

```bash
python -m benchmark.leakbench generate --out benchmark
python -m benchmark.leakbench run --cases benchmark --seeds 0-2 --workers 4 \
    --out benchmark/results/s_layer.json --md benchmark/results/s_layer_summary.md
```

Measured at v0.1.0 (seeds 0–2, 4 workers, 25–40 s on a laptop): **400/400 cases detected**, defect-level **P = R = F1 = 1.0000** over 540 defect instances, **0/400 clean controls flagged**, the static candidate count matched the injected truth in 400/400 cases. For the 380 cases whose magnitude has a clean-script reference, |Δ_cf − Δ_ref| ≤ 1e-5 in **99.74%** of cases and the mean absolute error is **1e-6**. The other 20 cases are the oversampling-before-split pattern, where the clean control evaluates on a different row set, so no clean-script reference exists; they are reported as `not_comparable` rather than scored. The single near match is `S-P12-iris` (KNNImputer), whose clean-script reference differs by 2.5e-4 only because its imputation ties depend on training-row order (see `benchmark/README.md`). See `benchmark/results/s_layer_summary.md` for the full per-family tables.

**R-stratum prescreen (pilot, `benchmark/r_prescreen`).** 16 application-oriented GitHub queries → 453 in-frame candidates → 335 pinned repository snapshots → 98 scripts selected by a static screen (60 repositories) → 31 analysable scripts (22 repositories) → **14 flagged scripts in 9 repositories (22 defect instances)**. Manual adjudication: **2 scripts with confirmed code-level leakage** (3 instances), **10 scripts whose overlap comes only from identical feature rows shared by the train/test splits** (13 instances, data-level), **2 false positives** from rolling-origin evaluation (6 instances); 2 further scripts that never hold out data are documented as known misses. The pilot also exposed and fixed two precision problems in the runtime ledger (see above); before the fixes the same 98 scripts produced 22 flagged scripts / 15 repositories / 174 instances. Full query table, funnel, per-script verdicts and limitations: `benchmark/r_prescreen/README.md`, `benchmark/results/r_prescreen_summary.md`.

## How it works

```
audited script ──► frontend (AST dataflow) ──► static candidates + repair edits
        │
        └──► instrumented run (ledger) ──► fit events with row identities
                                                │
               evaluation rows = rows passed to predict / predict_proba / score
                                 from user code (library-internal folds, scorer
                                 calls and in-sample diagnostics excluded)
                                                │
                                     contaminated = fit rows ∩ evaluation rows
                                                │
                    counterfactual replay: drop those rows from operator o only
                                  Δ(o) = S(π) − S(π₋ₒ)
                                                │
                         repair: rewrite fit args ──► replay ──► verify
```

- **`pipeaudit.frontend`** parses the script into an AST and propagates a small abstract state per variable: `FULL` (whole data set), `TRAIN`, `TEST`, `MIXED` (concatenation / resampling), `DUPLICATED` (the full data set replicated before the split) or `UNKNOWN`. It understands `train_test_split`, custom helpers whose name and arguments look like a split (e.g. `tr, te = split(y, seed)`), `transform` chains, index slicing (`X[tr]`), row concatenation (`np.vstack`, `np.concatenate`), self-replication (`X = np.concatenate([X, X[extra]])`) and scikit-learn pipelines built with `make_pipeline(...)` or `Pipeline(steps=[...])`. For a leaking `pipeline.fit(X, y)` it emits one candidate per step that is able to leak, with the step class as operator and the `pipeline.fit` line; steps outside the registry are reported as **uncovered**, never silently ignored.
- **`pipeaudit.ledger`** executes the script under thin wrappers. Data produced by patched loaders (`sklearn.datasets.make_*` / `load_*`) are `TrackedArray` objects carrying a per-row id; ids propagate through `transform` and row concatenation. For every fit-like call the ledger records the ids of the rows actually consumed. Arrays without tags (e.g. pandas frames, arrays reconstructed from scratch) fall back to BLAKE2b content hashes of their rows, and those hashes are propagated through row-preserving `transform` calls and concatenation, so duplicated rows are still caught by content after a DataFrame has been transformed. Evaluation rows are the rows passed to `predict`/`predict_proba`/`decision_function`/`score` **from user code**; three kinds of prediction are deliberately not counted: (i) predictions issued while a fit call is running (inner folds of `GridSearchCV`, `CalibratedClassifierCV`, `SelectFromModel`, …), (ii) predictions issued by library scoring machinery or on library worker threads (`cross_val_score`, scorers, per-tree predictions of a forest), and (iii) in-sample diagnostics whose row set is exactly the rows of a preceding fit of the same operator (e.g. `score(X_train, y_train)` next to `score(X_test, y_test)`), which are recorded as `insample_calls`. A fit event is **contaminated** when its rows intersect the evaluation rows. The R-stratum prescreen (`benchmark/r_prescreen`) is what motivated these provenance rules.
- **`pipeaudit.counterfactual`** builds the counterfactual pipeline `π₋ₒ` at runtime: during a replay, the evaluation rows are removed from operator `o`'s fit call only (its `X`, and `y` if it was passed). It replays the script over the requested seeds, reports the baseline, the injected-free reference (all defects fixed), the per-defect `Δ = S(π) − S(π₋ₒ)`, the total inflation, sequential contributions and, for ≤ `--shapley-max` defects, exact Shapley values. If removing evaluation rows leaves no training rows (training directly on the evaluation set), the counterfactual is reported as undefined instead of fabricated.
- **`pipeaudit.repair`** turns static edit plans into a minimal patch and writes a new script. By default it then replays the patched script under the ledger and checks two things: contamination count is zero, and the patched metric equals the counterfactual clean value (residual ≤ 1e-6).
- **`pipeaudit.semantics`** is the operator registry: **68 operators** — 28 predictive estimators, 11 feature selectors, 7 scalers/binners, 2 decomposition / projection operators (PCA, TruncatedSVD), 4 encoders, 3 imputers, 8 optional resamplers (imbalanced-learn), and 5 row-wise safe transformers (tagged but never flagged as leaking). Custom classes can be registered with `pipeaudit.semantics.register_operator(name, module, family)`.
- **`pipeaudit.cli`** exposes `scan`, `quantify`, `repair` and writes JSON / Markdown reports. `--fail-on {low,medium,high}` turns an audit into a CI gate (exit code 1).

## CLI reference

### `pipeaudit scan SCRIPT`

| Flag | Meaning |
|---|---|
| `--seed INT` | value of `PIPE_AUDIT_SEED` for the instrumented run (default 0) |
| `--metric KEY` | metric recorded by the script: `roc_auc`, `accuracy`, `f1`, `r2`, `rmse`, `mse`, `mae`, `precision`, `recall` or `auto` (default) |
| `--static-only` | do not execute the script; report static candidates only |
| `--json PATH` / `--md PATH` | write reports |
| `--fail-on {none,low,medium,high}` | exit 1 if a confirmed defect is at or above this severity (default `none`) |

### `pipeaudit quantify SCRIPT`

| Flag | Meaning |
|---|---|
| `--metric KEY` | metric to compare between baseline and counterfactual runs |
| `--seeds LIST` | seeds for replay: `0-9`, `0,2,4`, `0-4,9` (default `0`) |
| `--attribution {sequential,shapley,both,none}` | multi-defect attribution (default `sequential`; Shapley costs `2^k` replays per seed) |
| `--shapley-max INT` | skip Shapley above this many defects (default 6) |
| `--json PATH` / `--md PATH` | write reports |
| `--fail-on {...}` | same CI gate |

A script takes part in multi-seed replay by reading the seed from the environment:

```python
SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
```

If it ignores `PIPE_AUDIT_SEED`, the report says so and all seeds are identical replays.

### `pipeaudit repair SCRIPT`

| Flag | Meaning |
|---|---|
| `--out PATH` | where to write the patched script (default `<script>_repaired.py`) |
| `--seeds LIST` | seeds for the verification replay (default `0`) |
| `--no-verify` | skip the verification replay |
| `--json PATH` | write the JSON result (patch, diff, verification) |

Exit codes: `0` success, `1` CI gate triggered or verification failed, `2` error (missing file, metric not found, script crash).

## Operator coverage (v0.1.0)

| Group | Count | Leak family when fitted on evaluation rows |
|---|---|---|
| Predictive estimators (linear, SVM, neighbours, ensembles, trees, naive Bayes, MLP) | 28 | `full_data_model_fit` (test peeking) |
| Feature selectors (`SelectKBest`, `RFE`, `VarianceThreshold`, …) | 11 | `full_data_feature_selection` |
| Scalers / binners (`StandardScaler`, `MinMaxScaler`, `KBinsDiscretizer`, …) | 7 | `full_data_scaling` |
| Decomposition / projection (`PCA`, `TruncatedSVD`) | 2 | `full_data_decomposition` |
| Encoders (`OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, `LabelEncoder`) | 4 | `target_encoding` |
| Imputers (`SimpleImputer`, `KNNImputer`, `IterativeImputer`) | 3 | `full_data_imputation` |
| Resamplers from imbalanced-learn (`SMOTE`, `RandomOverSampler`, …; optional) | 8 | `pre_split_resampling` |
| Row-wise safe transformers (`Normalizer`, `Binarizer`, `PolynomialFeatures`, …) | 5 | never flagged; ids still tracked |

Two families are produced by the front end rather than a single operator: `duplicate_rows` (evaluation rows reach a fit call because the full data set was replicated before the split, or because rows were copied/resampled into training) and `unregistered_operator` (fallback for runtime events whose class is not in the registry). For a leaking pipeline step whose fitted rows are duplicated, the family is reported as `duplicate_rows` instead of the step's own family. `temporal_shuffle` is reserved in the family table but has no detector in v0.1.

## Known limitations (v0.1.0)

- **Global evaluation set (single split).** Evaluation rows are the union of rows passed to predict-like calls from user code over the whole run, and they are not handled per fold or per model yet. Library-internal folds (`cross_val_score`, `GridSearchCV`) are ignored, but an **explicit K-fold loop** in user code is flagged as contaminated -- each fold's training rows appear among the prediction rows of the other folds (5-fold probe: 10 of 10 fit events flagged) -- and a **rolling-origin / walk-forward** script (the year-2 block is the test set of the year-1 model and the training set of the year-2 model) is flagged for the same reason; the prescreen found 2 such rolling-origin false positives in 14 flagged scripts. Scripts that never hold out any rows (fit and score on exactly the same rows) are not reported as contaminated -- an evaluation-validity defect rather than test-set leakage; the prescreen lists 2 such known misses.
- **Content-hash identity and duplicated rows.** When row ids are unavailable (pandas inputs), overlap is decided on row content, so a data set whose train and test splits share identical feature rows produces a hit although the pipeline code is correct (10 of the 14 flagged prescreen scripts). Content hashes are not comparable across different feature spaces, so a transform fitted on a different feature block than the model's is not matched.
- **Static pass is not sound.** It is a candidate generator; the runtime ledger is the authority. Branches are analysed sequentially, helper function bodies are opaque (returns of unknown helpers are assumed to be full data). LeakBench pattern P19 deliberately hides the leaking `SelectKBest(...).fit(A, b)` inside a helper function: static candidates = 0, yet the leak is still confirmed and quantified at runtime, and one of the 400 cases is exactly this case.
- **Pipeline steps are recognised statically only for `make_pipeline(...)` and `Pipeline(steps=[...])` assigned to a variable** (or constructed inline in `.fit`); a pipeline stored in a list, built by a helper or subclassed is still caught at runtime.
- **Row identity** is positional only when data come from patched sklearn loaders (`make_classification`, `load_breast_cancer`, …), which return `TrackedArray`s. Arrays that lose tags — pandas `read_csv` frames, `np.asarray(...)` copies, lists — fall back to content hashes, which are propagated through row-preserving `transform` calls and concatenation. Hash fallback catches duplicated rows but cannot follow rows through feature transformations that do not preserve their content; tagged arrays are required for that.
- **Metric capture** hooks `sklearn.metrics` functions (`roc_auc_score`, `accuracy_score`, `f1_score`, `r2_score`, `mean_squared_error`, `root_mean_squared_error`, …). If several are called, the last call of the requested metric is used.
- **Automatic repair** covers plain full-data fit arguments (`fit(X, y)` → `fit(X[tr], y[tr])` or `fit(X_train, y_train)`), including every step of a leaking `pipeline.fit(X, y)` (→ `pipeline.fit(X_train, y_train)`). Concatenation / resampling defects are confirmed and quantified, but flagged as *no auto-repair*.
- **Unregistered estimators** are listed as uncovered and their fit calls are not instrumented until registered with `register_operator`.
- **Counterfactual re-runs assume determinism given the seed**; if the baseline run's evaluation rows change between replays for the same seed, the estimate is unreliable.

## Repository layout

```
pipeaudit/
  semantics.py      68-operator registry, leakage families, severities
  frontend.py       AST dataflow: candidates, uncovered operators, repair edits, pipelines
  ledger.py         runtime instrumentation, TrackedArray ids/hashes, contamination
  counterfactual.py Δ(o), sequential and Shapley attribution
  repair.py         byte-offset patching, unified diff, verification
  report.py         JSON / Markdown / text reports
  cli.py            pipeaudit scan | quantify | repair
examples/           highdim_leak, highdim_clean, scaler_leak, duplicate_leak
  repo_style/       make_pipeline, Pipeline(steps=...), SelectKBest pipeline, clean, 2 pandas scripts
benchmark/
  leakbench/        S stratum: catalog (20 data sets × 20 patterns), templates, generator, runner
  cases/            400 generated cases (leaky.py, clean.py, case.json); not tracked,
                    regenerate with `python -m benchmark.leakbench generate --out benchmark`
  manifest.jsonl    ground truth and file paths (relative to benchmark/)
  generation.json   ids and counts of the last generation
  r_prescreen/      R-stratum pilot: collect/fetch/select/worker/run_repos/summarize,
                    adjudication.json, candidates/repos/scripts/run_results (see its README)
  results/          s_layer.json, s_layer_summary.md, r_prescreen_summary.md/.json
tests/              57 unittest tests (≈4.5 s): registry, frontend, ledger, Δ, repair, CLI,
                    pipelines, duplicates, evaluation-row provenance, LeakBench
                    catalog/generator/runner, repo-style regressions
docs/               usage and architecture notes
templates/          GitHub Actions CI gate
```

## Tests

```bash
python -m unittest discover -s tests -v
```

57 tests, about four and a half seconds on a laptop; no network access and no datasets larger than 569 rows. The LeakBench smoke test generates 4 cases into a temporary directory and runs the full scan/quantify/clean-control pipeline on them; the generated `benchmark/cases/` is not required for the tests.

## CI gate

```yaml
- name: PipeAudit leakage gate
  run: |
    python -m pip install -e .
    pipeaudit scan my_pipeline.py --json pipeaudit_scan.json --fail-on high
```

See `templates/pipeaudit-gate.yml` for a complete workflow. Reports (`--json`) can be attached to a submission or kept as an artefact.

## Citation

If you use PipeAudit, please cite the SoftwareX manuscript (see `CITATION.cff`) and the archived release once its Zenodo DOI is registered.

## License

MIT — see `LICENSE.txt`.
