# PipeAudit architecture and conventions

## Pipeline

```
                 ┌─────────────────────────────┐
 script on disk ─► frontend._Scanner (AST)    │──► static candidates + edit plans + uncovered ops
                 └─────────────────────────────┘
                              │
                 ┌────────────▼────────────────┐
                 │ ledger.run_script           │  patches estimators, metrics, loaders, np.vstack
                 │  TrackedArray row ids        │  records fit events (operator, file, line, row ids)
                 │  eval rows = predict(X)      │  contaminates fit events that intersect eval rows
                 └────────────┬────────────────┘
                              │  RunResult
                 ┌────────────▼────────────────┐
                 │ counterfactual.quantify      │  replay with eval rows dropped from fixed ops
                 │  Δ(o), sequential, Shapley   │  report.json / report.md
                 └────────────┬────────────────┘
                              │
                 ┌────────────▼────────────────┐
                 │ repair.repair_script         │  byte-offset rewrite -> unified diff -> replay -> verify
                 └─────────────────────────────┘
```

## Row identity

- Data produced by patched `sklearn.datasets` loaders (`make_classification`,
  `make_regression`, `make_blobs`, `make_moons`, `make_circles`,
  `load_breast_cancer`, `load_wine`, `load_iris`, `load_diabetes`,
  `load_digits`, `load_linnerud`) are returned as `TrackedArray` with
  `_row_ids = arange(n)`.
- `TrackedArray.__getitem__` slices `_row_ids` with the row key (integer,
  slice, integer array, boolean mask) and clears them for scalar indexing.
- Wrapped `transform` / `fit_transform` attach the input's row ids to the
  output when the output has one row per input row.
- `np.vstack`, `np.concatenate(axis=0)` and `np.row_stack` concatenate the
  `_row_ids` of tracked inputs, which gives duplicated rows their original
  evaluation identity.
- Any other array (untagged) uses 64-bit BLAKE2b hashes of its rows. An
  untagged fit event and an untagged predict input can therefore still be
  compared by content (duplicate detection), but untagged arrays cannot be
  followed through feature transformations.
- Row content hashes are **propagated** when an untagged array is transformed
  row-for-row (`_wrap_transform` attaches the input's source-row hashes to the
  output when the row count is unchanged) and when untagged arrays are
  concatenated (`_wrap_concat`). A pandas DataFrame that is scaled and then
  predicted is therefore still matched by content, which is what the
  `pandas_*` regression scripts in `examples/repo_style/` exercise.
- `TrackedArray.__getitem__` also tolerates NumPy internals such as `arr[()]`
  (0-d view) and `np.sort(arr, axis=0)`; it never raises on a key shape it
  cannot map to rows.

## Contamination

A `FitEvent` is created for every patched `fit` call. Evaluation rows are
collected from wrapped `predict`, `predict_proba`, `predict_log_proba`,
`decision_function`, `score` calls made by **user code**, with three
provenance rules:

1. predictions issued while a fit is running (`RuntimeLedger._fit_depth` > 0,
   e.g. the inner folds of `GridSearchCV`, `CalibratedClassifierCV`,
   `SelectFromModel`) are ignored;
2. predictions issued by library internals are ignored: a stack walk from the
   wrapper up to the first user / repository frame treats frames from
   `sklearn/model_selection/`, the scoring machinery (`metrics/_scorer.py`, …)
   and library-spawned worker threads (`joblib`, e.g. per-tree predictions of a
   forest) as internal, while delegation frames (`pipelines.py`) are walked
   through so that `pipeline.predict(X_test)` still counts;
3. a prediction whose rows are exactly the rows of an earlier fit of the same
   operator (an in-sample diagnostic such as `score(X_train, y_train)` beside
   `score(X_test, y_test)`) is stored in `RunResult.insample_calls` instead.

After the run:

- `eval_ids` = union of row ids passed to the counted calls;
- `eval_hashes` = union of row-hash arrays of untagged predict inputs;
- `hit_ids = intersect(ev.ids, eval_ids)`; if non-empty, `hit_mode="id"`;
  otherwise `hit_hashes = intersect(ev.hashes, eval_hashes)`; if non-empty,
  `hit_mode="hash"`;
- `eval_rows_touched` = size of the hit set (unique hash values in hash mode);
  `contaminated = touched > 0`.

Consequences: a script that evaluates only on the rows it fitted is not
reported (no held-out evaluation at all — an evaluation-validity defect, not
test-set leakage), and evaluation rows are unioned over the whole run. Two
consequences follow from the global union: a rolling-origin workflow can be
flagged when a later model is trained on the block an earlier model was
tested on, and an explicit user-level K-fold loop is flagged because every
fold's training rows are prediction rows of the other folds. All three are
listed as known limitations in the README; the R-stratum prescreen
quantifies them on real repositories and left fold-aware evaluation sets
for the next release.

Deduplicated defects group events by `(operator, file, line)` and keep the
maximum touched count and the number of occurrences.

## Counterfactual filter

For a fixed defect `o`, the ledger receives
`filter_ops = {op_key: {"mode": "id", "ids": ...}}` (or hash mode). When the
patched `fit` at that call site runs, rows whose identity is in the hit set are
removed from the first positional argument (and from `y` when its length
matches). If no rows remain, `CounterfactualUndefined` is raised and that
replay is reported as undefined. Replays use the same `PIPE_AUDIT_SEED`, so the
data split and evaluation rows are identical to the baseline run.

## Static state machine

States: `FULL`, `TRAIN`, `TEST`, `MIXED`, `DUPLICATED`, `UNKNOWN`, `IDX_TRAIN`,
`IDX_TEST`, `ESTIMATOR`. Each variable also carries an `origin`:
`split`, `split_idx`, `concat`, `concat_self`, `split_dup`, `dup_transform`,
`transform`, `call`, `data`, `slice`, `expr`.
`DUP_ORIGINS = {concat, split_dup, concat_self, dup_transform}` marks variables
whose rows are not a plain train/test partition.

- `X, y = make_data(seed)` → `FULL` (unknown data-producing calls are assumed
  to return full data; this only generates candidates, it never confirms them).
- `X_train, X_test, y_train, y_test = train_test_split(X, y, ...)` →
  `TRAIN`, `TEST`, `TRAIN`, `TEST`; `X → X_train`, `y → y_train` for repairs.
  If any input is `DUPLICATED`, every output becomes `MIXED` with origin
  `split_dup`, so the later fit is flagged with family `duplicate_rows`.
- `X = np.concatenate([X, X[extra]])` / `np.vstack` of the full data with
  itself → `DUPLICATED`, origin `concat_self`. Only applied when the source is
  still `FULL`/`DUPLICATED`; replicating *training* rows after a split is
  legitimate oversampling and stays `TRAIN`.
- `tr, te = split(y, seed)` where the first argument looks like labels or the
  helper name contains `idx`/`index` → `IDX_TRAIN`, `IDX_TEST`; `X[tr]` →
  `TRAIN`, `X[te]` → `TEST`.
- `obj.transform(X)` → state of `X`; if `X` is `DUPLICATED` the origin becomes
  `dup_transform` so the duplication still reaches a later fit.
- `np.vstack([a, b])` / `np.concatenate([a, b])` → `MIXED` if any input is
  `TEST` or `MIXED`, else `DUPLICATED` if any input is `DUPLICATED`, else
  `FULL` if any input is `FULL`, else `TRAIN` if all are `TRAIN`.
- `p = make_pipeline(a, b, ...)` or `Pipeline(steps=[("a", a), ("b", b), ...])`
  → `ESTIMATOR` with `classes[p] = "Pipeline"` and `pipeline_ops[p] = [class
  names in order]`. `pipeline.fit(X, y)` registers one fit site per step that
  has a leakage family (operator = step class, line = the `pipeline.fit` line,
  method = `fit inside a pipeline`); a step whose state-derived origin is in
  `DUP_ORIGINS` gets family `duplicate_rows`; steps not in the registry go to
  `uncovered`. Repair edits replace the call arguments as a whole with
  `X_train`/`y_train` when the state is `FULL`.
- `FULL`/`TEST`/`MIXED`/`DUPLICATED` passed to a statistics-reading registered
  fit → candidate. If the argument traces to a duplicated row set (directly,
  through a transform, or through a repeated split), the family becomes
  `duplicate_rows`.

## Repair edits

Candidates in `REPAIRABLE_FAMILIES` receive byte-offset edits computed from
`ast` node positions (`lineno`, UTF-8 byte `col_offset`). Only arguments whose
state is not already `TRAIN` are edited; if any required argument has no
training-row replacement, the whole candidate is marked not repairable (no
partial patches).

## Determinism and seeds

Scripts read the seed from `PIPE_AUDIT_SEED` (set by `run_script`). `quantify`
uses the seed list for both baseline and counterfactuals; the counterfactual
filter is derived from the baseline run of the **same seed**.

## Files

| File | Role |
|---|---|
| `pipeaudit/semantics.py` | `OpSpec`, `REGISTRY`, families, severity, `register_operator` |
| `pipeaudit/frontend.py` | `scan_script`, `ScanResult`, `Candidate` |
| `pipeaudit/ledger.py` | `TrackedArray`, `RuntimeLedger`, hooks, `run_script`, `RunResult` |
| `pipeaudit/counterfactual.py` | `quantify_script`, `parse_seeds`, `build_filter_specs` |
| `pipeaudit/repair.py` | `repair_script`, `apply_edits`, `make_diff` |
| `pipeaudit/report.py` | report builders, text/Markdown/JSON rendering |
| `pipeaudit/cli.py` | argparse CLI |
| `benchmark/leakbench/catalog.py` | 20 data sets + 20 injection patterns with expected defects |
| `benchmark/leakbench/patterns.py` | leaky / clean script renderers for every pattern |
| `benchmark/leakbench/generator.py` | writes cases, `manifest.jsonl`, `generation.json` |
| `benchmark/leakbench/runner.py` | scan + quantify + clean control + summary JSON/Markdown |
