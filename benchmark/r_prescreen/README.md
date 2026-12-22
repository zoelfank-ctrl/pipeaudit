# LeakBench R stratum - real-repository prescreen (pilot)

This directory holds the **R-stratum prescreen** of LeakBench: a small, pinned
sample of public scikit-learn repositories that is audited end-to-end with
PipeAudit and adjudicated by hand. It is the evidence behind the "real
repositories" paragraph of the manuscript, and the scaffold for the full
600-repository R stratum.

The pilot answers one question: *does the runtime contamination check keep its
precision when it leaves the controlled S stratum and meets code written by
other people?* It also documents what had to be fixed in the tool after the
first pass over real code.

## 1. Sampling frame

Repository search on GitHub (REST search API, `fork:false`, `archived:false`,
`language:python`), 20 queries, 40 results each, sorted by stars, evaluated on
2026-12-22. Queries Q1-Q4 are library-style queries and were used for
exploration only; **Q5-Q20 are the application-oriented execution frame**.

| id | query | role |
|---|---|---|
| Q1 | `scikit-learn in:readme language:python stars:10..800 size:100..4000 archived:false` | exploration |
| Q2 | `"machine learning" "project" in:readme language:python stars:10..800 size:100..4000 archived:false` | exploration |
| Q3 | `"data science" "machine learning" in:readme language:python stars:10..800 size:100..4000 archived:false` | exploration |
| Q4 | `"classification" "sklearn" in:readme language:python stars:5..500 size:100..3000 archived:false` | exploration |
| Q5 | `"titanic" "machine learning" language:python stars:10..500 size:100..3000 archived:false` | frame - all candidates |
| Q6 | `"customer churn" language:python stars:5..500 size:100..3000 archived:false` | frame - all candidates |
| Q7 | `"house price" prediction language:python stars:5..500 size:100..3000 archived:false` | frame - all candidates |
| Q8 | `"prediction" "scikit-learn" "train_test_split" in:readme language:python stars:5..300 size:100..3000 archived:false` | frame - all candidates |
| Q9 | `topic:machine-learning-projects language:python stars:5..1000 size:100..4000 archived:false` | frame - all candidates |
| Q10 | `"kaggle" "scikit-learn" in:readme language:python stars:10..500 size:100..3000 archived:false` | frame - all candidates |
| Q11 | `churn prediction in:name,description language:python stars:3..500 size:50..2000 archived:false` | frame - top 20 by stars |
| Q12 | `house price prediction in:name,description language:python stars:3..500 size:50..2000 archived:false` | frame - top 20 by stars |
| Q13 | `titanic in:name,description language:python stars:5..800 size:50..2000 archived:false` | frame - top 20 by stars |
| Q14 | `machine learning project in:name,description language:python stars:5..600 size:100..2000 archived:false` | frame - top 20 by stars |
| Q15 | `diabetes prediction in:name,description language:python stars:3..500 size:50..2000 archived:false` | frame - top 20 by stars |
| Q16 | `"fraud detection" in:name,description language:python stars:3..500 size:50..2500 archived:false` | frame - top 20 by stars |
| Q17 | `"loan" prediction in:name,description language:python stars:3..500 size:50..2000 archived:false` | frame - top 20 by stars |
| Q18 | `"disease prediction" in:name,description language:python stars:3..500 size:50..2000 archived:false` | frame - top 20 by stars |
| Q19 | `"student performance" prediction in:name,description language:python stars:3..500 size:50..2000 archived:false` | frame - top 20 by stars |
| Q20 | `"sentiment analysis" sklearn in:name,description,readme language:python stars:3..500 size:100..2500 archived:false` | frame - top 20 by stars |

Candidate filters (`collect.py`): Python, repository size 30 KB - 4 MB,
at least 3 stars, not a fork, not archived. A license is **recorded but not
required** (184 of the 335 snapshotted repositories ship no license file).

## 2. Snapshot, script selection, audit

| step | module | what it does |
|---|---|---|
| 1. candidates | `collect.py` | GitHub search, filters, ranking; raw responses cached in `candidates_raw.json` |
| 2. snapshots | `fetch.py` | `git ls-remote` resolves the default-branch HEAD to a commit SHA; `https://codeload.github.com/<owner>/<repo>/tar.gz/<sha>` is extracted (only `.py` <= 400 KB and small data files <= 2 MB, path-traversal checked); metadata in `repos.jsonl` |
| 3. script screen | `select.py` | keeps `.py` files that (i) import scikit-learn, (ii) call `.fit` / `.fit_transform`, (iii) call a supported metric or `.score(`; drops test files, scripts that touch the network, scripts with unavailable imports; at most 4 scripts per repository -> `scripts.json` |
| 4. audit | `run_repos.py` + `worker.py` | one subprocess per script (`--script --repo-root --out [--quantify]`), 45 s run timeout / 60 s quantify timeout, whole process tree killed on timeout, single-threaded BLAS, `PIPE_AUDIT_SEED=0`, `MPLBACKEND=Agg`; the script runs from its own directory and, on `missing_data`, once more from the repository root; results appended to `run_results.json` |
| 5. adjudication | `adjudication.json` | every flagged script read in full (source + data), verdict + reason + evidence lines |
| 6. digest | `summarize.py` | writes `benchmark/results/r_prescreen_summary.{json,md}` |

Reproduce (from the `PipeAudit` root; the extracted trees live outside the
repository, under `%TEMP%/pa_r_prescreen` on Windows or `$TMPDIR/pa_r_prescreen`,
overridable with `PA_R_PRESCREEN_DIR`):

```bash
python -m benchmark.r_prescreen.collect          # needs network; ~4 min (search rate limit)
python -m benchmark.r_prescreen.fetch --workers 8
python -m benchmark.r_prescreen.select
python -m benchmark.r_prescreen.run_repos --workers 4
python -m benchmark.r_prescreen.summarize
```

`run_repos.py` resumes from `run_results.json` (delete the file to re-run
everything); `--only <substring>` re-audits a subset.

## 3. Result funnel

| stage | n |
|---|---|
| candidates after filters (20 queries) | 598 |
| candidates inside the execution frame (Q5-Q20) | 453 |
| pinned snapshots | 335 |
| scripts selected by the static screen (60 repositories) | 98 |
| scripts excluded by the screen | 118 (missing_dependency 110, network_marked 8) |
| scripts audited | 98 |
| - ok_metric | 24 |
| - ok_no_metric | 9 |
| - missing_data | 25 |
| - missing_dependency | 22 |
| - runtime_error | 17 |
| - timeout | 1 |
| analysable scripts (>= 1 fit event and >= 1 evaluation call) | **31** in 22 repositories |
| flagged scripts | **14** in 9 repositories, 22 defect instances |
| clean analysable scripts | 17 |

Counterfactual quantification ran for the 14 flagged scripts: 10 produced a
clean-ratio, 4 failed (`missing_data` after the flagged lines, a crash later in
the script, or a quantify timeout).

## 4. Manual adjudication

Verdicts are stored per script in `adjudication.json` (with the source lines
that justify each verdict). Definitions:

| verdict | definition |
|---|---|
| **TP** | the rows consumed by the flagged fit are rows the script itself scores: confirmed leakage |
| **TP-dup** | the overlap exists only because the data set contains feature rows that are identical between the training and the evaluation split; the pipeline code is correct (data-level duplication) |
| **FP** | the overlap is an artefact of the tool's global evaluation-set definition (rolling-origin reuse across models, dead-end transform) |
| **MISS** | no held-out split at all (fit and score on exactly the same rows): outside the contamination criterion, listed as a known limitation |

| verdict | scripts | repositories | defect instances |
|---|---|---|---|
| TP | 2 | 2 | 3 |
| TP-dup | 10 | 7 | 13 |
| FP | 2 | 1 | 6 |

**Confirmed code-level leakage (2 scripts).**

- `Kanjo-Elkamira-Ndi/Churn-Prediction-Model-Lab-2-/decision tree.py` - splits by
  time period and scores the test set correctly, then "evaluates on Year 2" on
  `data_set.iloc[:4000]`, which contains the 2,000 training rows; the printed
  Year-2 ROC-AUC is in-sample contaminated (flagged events: scaler L37, tree
  L41, 2,000 rows each; root cause is the evaluation call at L67).
- `manimozhijeganathan-art/Student-Performance-Prediction-ML/student_performance.py` -
  `SimpleImputer(strategy="mean").fit_transform(X)` on the full 6,607-row matrix
  before `train_test_split`; the 1,269 test rows enter the imputation
  statistics. Flagged on the imputer (L37), not on the model. Counterfactual
  inflation is negligible (-2e-06): the defect is real, its magnitude is small.

**Data-level duplicate overlap (10 scripts).** Coarse tabular features
(bedrooms/bathrooms/sqft_living, student scores, telco churn) repeat across the
thresholds of train/test splits:

| repository / script | rows touched | evidence |
|---|---|---|
| `Aj230910/house-price-prediction-linear-regression/train_model.py` | 1,784 | 84% of 21,613 rows sit in duplicate feature groups (3 predictors); Delta_cf = +0.0128 |
| `uzumstanley/ML-Based-House-House-Price-Prediction-Web-App/...app.py` | 1,202 | 1,383 of 7,205 test rows equal a train row on 5 discrete features; Delta_cf = -0.0009 |
| `xdityx/Churn-Mlops-System/models/train_baseline.py` | 15 | raw telco-churn matrix has 40 duplicated feature rows; Delta_cf = -7.5e-05 |
| `yashrajagawane/multiple-disease-prediction-system/train_heart_model.py` | 1 | 1 test row equals a train row (0 full-row duplicates -> differs in the target only) |
| `yashrajagawane/multiple-disease-prediction-system/train_liver_model.py` | 68 | Liver.csv has 13 exact duplicate rows plus feature-only duplicates |
| `emirhanai/.../svm-ozone-linear.py`, `svm-ozone-rbf.py` | 1 each | one shared feature row; PCA is fitted on X_train only (correct) |
| `bhanukumardev/health-symptom-predictor/ml-model/src/train.py` | 1 | 15-row built-in sample (12 train / 3 test); Delta_cf = -0.333 is an artefact of the 3-row test set |
| `JAYASIMMA/Student_performance_Prediction/Decision Tree/desicion_classifier.py`, `Logistic_regression/Logistic_reg.py` | 4 each | 4 of 16 test rows duplicate train rows in 80 rows; Delta_cf = 0 |

**False positives (2 scripts, one repository).**
`Kanjo-.../decision2.py` and `model2.py` evaluate by rolling origin over
disjoint year blocks (`divide_into_years`): the year-1 model is scored on year 2
and the year-2 model is then trained on year 2 - standard walk-forward
validation. PipeAudit unions the evaluation rows over the whole run, so the
year-2 fit intersects the rows scored by the year-1 model. The two flagged
scalers in each script fit the year-2 / year-3 feature blocks, but their output
only feeds `explore_correlations` (heatmaps), never a model.

**Known misses (2 scripts).** `evgpat/streamlit_demo/model.py` fits a forest on
all rows and prints the accuracy on those same rows ("Model accuracy is 0.945");
`BlueRingsLabs/no-shortcuts/.../lab_02_3_least_squares.py` prints training R^2
and says so. Neither holds out any rows, so the in-sample exclusion suppresses
them and the static pass has no candidate either (the frame is produced by a
helper). This is an evaluation-validity defect (no hold-out), not test-set
leakage.

## 5. What the pilot changed in PipeAudit

The first prescreen pass (same frame, 98 scripts) flagged **22 scripts in 15
repositories (174 defect instances)**, of which the adjudication showed that
most were artefacts of how evaluation rows were collected. Two precision fixes
followed, both in `pipeaudit/ledger.py`:

1. **Evaluation-row provenance.** Predictions issued while a fit is running
   (`RuntimeLedger._fit_depth`) or by library scoring machinery
   (`GridSearchCV` folds, `CalibratedClassifierCV`, `cross_val_score`,
   `scoring` callables, `joblib` worker threads of a forest) are no longer
   recorded as the script's evaluation set. Removed:
   `lab_18_3_calibration.py` (inner CV of `CalibratedClassifierCV`),
   `Rishika-N07/diabetes-prediction/main.py` (52 instances from
   `GridSearchCV`), `Saurabh8227/diabetes-risk-prediction/06_tuning_explainability.py`
   (91 instances from `GridSearchCV`), `justMouad/customer-churn-analysis`
   (cross_val_score + joblib per-tree predictions on worker threads).
2. **In-sample diagnostic predictions.** A prediction whose row set is exactly
   the rows of a preceding fit of the same operator (`score(X_train, y_train)`
   next to `score(X_test, y_test)`) is kept as `insample_calls` and no longer
   enters the evaluation set. Removed: `sudhanvalabs/mlship`,
   `DeepmindHub/python-` (2 scripts), `BlueRingsLabs/.../lab_02_3_least_squares.py`,
   `evgpat/streamlit_demo/model.py`.

Unit tests for both behaviours: `tests/test_ledger.py`
(`test_insample_score_is_not_an_evaluation_set`,
`test_gridsearch_inner_folds_are_not_evaluation_rows`,
`test_forest_cv_and_worker_threads_are_not_evaluation_rows`).
The S stratum was re-run after the fixes and is unchanged: 400/400 cases,
defect-level P = R = F1 = 1.0 (540 instances), 0/400 clean controls flagged,
380 comparable cases exact 99.74%, within 1e-3 100%.

The before/after numbers are: 22 flagged scripts / 15 repositories / 174
instances -> 14 / 9 / 22. The 8 de-flagged scripts are the three CV-internal
ones (`lab_18_3_calibration.py`, `Rishika-N07/diabetes-prediction`,
`Saurabh8227/diabetes-risk-prediction`) and the five in-sample-diagnostic ones
(`mlship`, `DeepmindHub/python-` x2, `evgpat/streamlit_demo`,
`lab_02_3_least_squares.py`). `justMouad/customer-churn-analysis` appeared as a
transient flag between the two fixes (a `cross_val_score` + `joblib` worker-thread
case, 1,200 instances) and is clean after fix 1.

## 6. Limitations

See section 5 of `benchmark/results/r_prescreen_summary.md` (kept there so the
report and the JSON digest always agree). In short: small non-random pilot
frame; 47 of 98 scripts not runnable on the audit machine (missing data files
or dependencies); single seed; 45 s timeout; content-hash identity produces
TP-dup overlaps on coarse tabular data and cannot match rows across different
feature spaces; evaluation rows are unioned over the whole run, which
mis-flags rolling-origin workflows; scripts without any held-out rows are
outside the criterion.

## 7. Files

| file | content |
|---|---|
| `collect.py`, `fetch.py`, `select.py`, `run_repos.py`, `worker.py`, `summarize.py` | the prescreen pipeline |
| `candidates_raw.json` | cached GitHub search responses |
| `candidates.json` | 598 filtered candidates, by query, with stars/size/license |
| `repos.jsonl` | one line per snapshot: SHA, license, stars, kept `.py` files |
| `scripts.json` | 98 selected scripts, 118 excluded with reason |
| `run_results.json` | per-script scan, events, defects, quantification |
| `adjudication.json` | verdicts, reasons, evidence lines; known misses |
| `../results/r_prescreen_summary.md` | report table (generated) |
| `../results/r_prescreen_summary.json` | the same, machine-readable (generated) |
