# LeakBench

LeakBench is the executable ground-truth benchmark that accompanies PipeAudit.
v0.1.0 ships the controlled synthetic stratum (**S**); the real-repository
stratum (R) exists as a pinned **prescreen pilot** (`benchmark/r_prescreen`, 335
repositories, 98 audited scripts, adjudicated by hand), and the clean-control
stratum (E) is embedded in S.

## Strata

| Stratum | Size | Content | Status |
|---|---|---|---|
| S — controlled synthetic | 400 | 20 data sets × 20 injection patterns; every case ships a leaky script and a clean control script | **implemented** (`benchmark/leakbench`) |
| R — real repositories | 600 (target) | ML/DS paper repositories with runnable code, popular teaching repositories, public notebooks | **pilot prescreen** (`benchmark/r_prescreen`: 335 pinned repositories → 98 scripts → 31 analysable → 14 flagged, adjudicated); full 600 planned |
| E — clean controls | — | unmodified copies of S | **implemented inside S** (`clean.py` per case) |

## Layout

```
benchmark/
  leakbench/
    catalog.py     20 data sets (4 sklearn built-ins + 16 synthetic) and 20 injection patterns
    patterns.py    leaky/clean script templates: render_<pattern>(dataset, clean) -> source
    generator.py   writes cases/, manifest.jsonl, generation.json
    runner.py      scan + quantify every leaky case, run every clean control, summarise
    __main__.py    python -m benchmark.leakbench generate | run
  cases/           400 generated cases (<case_id>/leaky.py, clean.py, case.json);
                   not tracked in git - regenerate with the command below
  manifest.jsonl   one JSON object per case (file paths are relative to benchmark/)
  generation.json  pattern / dataset ids and counts of the last generation
  results/         s_layer.json (~575 KB) and s_layer_summary.md
  r_prescreen/     R-stratum pilot: collect.py, fetch.py, select.py, worker.py,
                   run_repos.py, summarize.py, adjudication.json, data files
                   (see r_prescreen/README.md)
  results/r_prescreen_summary.md, r_prescreen_summary.json
```

## Commands

```bash
# from the repository root (PipeAudit/)
python -m benchmark.leakbench generate --out benchmark
python -m benchmark.leakbench run --cases benchmark --seeds 0-2 --workers 4 \
    --out benchmark/results/s_layer.json --md benchmark/results/s_layer_summary.md

# subsets, e.g. one pattern or two data sets
python -m benchmark.leakbench generate --out /tmp/lb --dataset breast_cancer --pattern pipeline_fit_full
python -m benchmark.leakbench run --cases benchmark --pattern oversample_before_split --limit 4
```

`run` accepts `--generate` to regenerate `--cases` before running, and
`--quiet` to suppress the per-case progress lines. Every script reads the seed
from `PIPE_AUDIT_SEED`, so all results are reproducible.

## S stratum schema

Each case is `cases/<case_id>/` with `leaky.py`, `clean.py` and `case.json`,
where `case_id = S-<pattern id>-<dataset id>` (e.g. `S-P01-breast_cancer`).
`manifest.jsonl` holds one JSON object per case:

```json
{
  "case_id": "S-P01-breast_cancer",
  "pattern": {"id": "P01", "name": "scaler_full_fit", "family": "full_data_scaling",
              "macro": "preprocessing", "macro_label": "...", "description": "...",
              "static_candidates": 1, "repair": "auto", "magnitude_reference": "clean_script"},
  "dataset": {"id": "breast_cancer", "n": 569, "p": 30, "n_classes": 2, "description": "..."},
  "metric": "roc_auc", "test_fraction": 0.3, "seed_env": "PIPE_AUDIT_SEED",
  "files": {"leaky": "cases/S-P01-breast_cancer/leaky.py",
            "clean": "cases/S-P01-breast_cancer/clean.py"},
  "expected": {"defects": [{"operator": "StandardScaler", "family": "full_data_scaling"}]}
}
```

## Injection patterns (20)

| id | name | expected defects | repairable |
|---|---|---|---|
| P01 | `scaler_full_fit` | StandardScaler | yes |
| P02 | `minmax_full_fit` | MinMaxScaler | yes |
| P03 | `scaler_fit_transform_pre_split` | StandardScaler (via `fit_transform`) | no |
| P04 | `robust_full_fit` | RobustScaler | yes |
| P05 | `imputer_full_fit` | SimpleImputer (median) | yes |
| P06 | `imputer_fit_transform_pre_split` | SimpleImputer | no |
| P07 | `selectk_full_fit` | SelectKBest | yes |
| P08 | `variance_threshold_full_fit` | VarianceThreshold | yes |
| P09 | `select_from_model_full_fit` | SelectFromModel (+ nested LogisticRegression at runtime; static sees 1) | yes |
| P10 | `onehot_full_fit` | OneHotEncoder | yes |
| P11 | `target_encoder_full_fit` | TargetEncoder | yes |
| P12 | `knn_imputer_full_fit` | KNNImputer | yes |
| P13 | `peeking_model_fit_on_full` | LogisticRegression | no |
| P14 | `pipeline_fit_full` | StandardScaler + LogisticRegression | yes |
| P15 | `pipeline_selectk_full` | StandardScaler + SelectKBest + LogisticRegression | yes |
| P16 | `oversample_before_split` | StandardScaler + LogisticRegression (`duplicate_rows`) | no |
| P17 | `duplicate_test_rows_into_train` | StandardScaler + LogisticRegression (`duplicate_rows`) | no |
| P18 | `pca_full_fit` | PCA | no |
| P19 | `helper_function_full_fit` | SelectKBest hidden in a helper body; static candidates = 0 | no |
| P20 | `compound_scaler_selector_full` | StandardScaler + SelectKBest (index-split style) | yes |

Data sets: 4 sklearn built-ins (`breast_cancer`, `wine`, `iris`, `digits`) and
16 `make_classification` configurations spanning binary/multiclass, balanced /
imbalanced, small / wide / sparse / noisy / overlapping regimes.

## Metrics computed by `run`

- **Defect level** — multiset match of `(operator, family)` against `expected.defects`:
  micro precision / recall / F1, plus per-family P/R/F1.
- **Case level** — a case is detected when its predicted defect set equals the expected one.
- **Static agreement** — `static_ok`: number of static candidates equals the injected truth
  (P19 is the deliberate exception: its leak is inside a helper function and static
  analysis is not expected to see it; it is scored through the runtime confirmation path).
- **Clean control (E)** — the clean script of each case is run and must not flag any defect;
  `clean_control.false_positive_rate` is the share of clean scripts flagged.
- **Magnitude** — `Δ_ref = S(leaky) − S(clean_script)` vs the counterfactual `Δ_cf` from
  `quantify`; exact tolerance `1e-5`, near tolerance `1e-3`. P16 is `not_comparable`
  because resampling before the split changes which rows are evaluated, so the clean
  script is not a like-for-like reference.

## Measured result at v0.1.0 (seeds 0–2, 4 workers, wall 25–40 s on a laptop)

| | value |
|---|---|
| cases | 400 (leaky + clean control each) |
| case detection | 400/400 (recall 1.0000) |
| defect-level P / R / F1 | 1.0000 / 1.0000 / 1.0000 (540 instances) |
| static candidate count matches truth | 400/400 |
| clean controls flagged (FPR) | 0/400 (0.0000) |
| magnitude, comparable cases | 380 |
| exact (\|Δ_cf − Δ_ref\| ≤ 1e-5) | 0.9974 |
| within 1e-3 | 1.0000 |
| mean \|error\| | 0.000001 |
| not comparable | 20 (all P16) |

Per-family tables are in `results/s_layer_summary.md`. One of the 380 comparable
cases is not exact: `S-P12-iris` (KNNImputer), where the clean-script reference is
−0.000247 and the counterfactual gives 0.0. The gap is not a counterfactual error:
`KNNImputer` breaks distance ties by the order of its stored training rows, and
`train_test_split` shuffles those rows, so the clean program is not numerically
equivalent to "the same program with the evaluation rows removed". The counterfactual
(which keeps original row order) is the right like-for-like comparison; the case is
within 1e-3 and is reported as a near match rather than an exact one.

### R-stratum prescreen (pilot)

A first small pass over real code: 16 application-oriented GitHub search
queries (Q5–Q20) → 453 in-frame candidates → 335 pinned snapshots (default-branch
HEAD SHA) → 98 scripts selected by a static screen (60 repositories) → 31
analysable scripts (at least one fit event and one evaluation call, 22
repositories) → **14 flagged scripts in 9 repositories (22 defect instances)**.
Every flagged script was read and adjudicated (`r_prescreen/adjudication.json`):

| verdict | scripts | repositories | defect instances |
|---|---|---|---|
| TP — confirmed leakage (evaluation rows consumed by a fit) | 2 | 2 | 3 |
| TP-dup — overlap only from identical feature rows shared by the two splits | 10 | 7 | 13 |
| FP — artefact of the global evaluation-row union (rolling-origin reuse) | 2 | 1 | 6 |

The two confirmed leaks are a "Year 2" evaluation on `data_set.iloc[:4000]`
(which contains the 2,000 training rows) and a `SimpleImputer.fit_transform(X)`
on the full matrix before `train_test_split` (magnitude Δ_cf = −2e-06). The
pilot also drove two precision fixes in the runtime ledger (evaluation rows now
ignore predictions issued inside library fitting / model-selection scoring /
worker threads, and in-sample `score(X_train, y_train)` diagnostics are kept
separate); the first pass over the same 98 scripts had flagged 22 scripts /
15 repositories / 174 instances. The S stratum was unchanged by the fixes.
Details, the query table and the limitations are in `r_prescreen/README.md` and
`results/r_prescreen_summary.md`.

### Reading these numbers honestly

The S stratum is generated and evaluated by the same project, so 400/400 is a
**self-consistency check of the executable ground truth and of the reference
implementation**, not an independent estimate of how well PipeAudit generalises.
Two things make it non-trivial anyway: (i) the leaky and clean scripts are different
programs, and the magnitude reference is computed by running the clean program, so a
wrong counterfactual shows up immediately as a non-zero |error|; (ii) two patterns
(P16, P19) are designed to sit outside the static pass and can only be caught by the
runtime ledger. The R-stratum prescreen above is the first test on code written by
others: 2 of 14 flagged scripts are confirmed code-level leaks, 10 are data-level
duplicate-row overlaps, 2 are rolling-origin false positives, and 2 scripts with no
hold-out split are known misses. The full 600-repository R stratum is the next
release.

## Roadmap

- **Full R stratum (600 real repositories)** — scale the prescreen pipeline to the
  target size, two adjudicators on at least 15% of the flagged scripts (report
  Cohen's κ), and tighten the two known sources of TP-dup / FP noted in
  `r_prescreen/README.md` (duplicate-aware row identity across splits; per-model,
  per-time slicing of the evaluation set for rolling-origin workflows).
- **E stratum as a standalone stratum** — clean copies of externally collected
  repositories, to estimate the false-positive rate on code that was not written here.
- **More patterns** — K-fold-aware evaluation rows, temporal shuffling, model-selection
  peeking, imbalanced-learn resampling (requires the optional dependency).
