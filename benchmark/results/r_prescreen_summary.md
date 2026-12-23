# LeakBench R stratum - real-repository prescreen (pilot)

Generated 2026-12-23T14:43:13 by `python -m benchmark.r_prescreen.summarize`.

## 1. Sampling funnel

| stage | n | note |
|---|---|---|
| GitHub repository-search queries | 20 | 4 library-style queries (Q1-Q4) used for exploration only; 16 application-oriented queries (Q5-Q20) form the execution frame |
| candidates after filters | 598 | Python, 30 KB - 4 MB, >= 3 stars, not a fork, not archived; license recorded but not required |
| candidates inside the execution frame | 453 | Q5-Q10: all candidates; Q11-Q20: top 20 by stars per query |
| pinned snapshots (default-branch HEAD SHA) | 335 | tarball per SHA; only `.py` (<= 400 KB) and small data files extracted |
| repository candidates without a license file | 184 | recorded per snapshot, see `repos.jsonl` |
| scripts selected by the static screen | 98 in 60 repositories | imports sklearn, calls `.fit` / `.fit_transform`, calls a metric or `.score(`, no network access, all imports available; max 4 scripts per repository |
| scripts excluded by the screen | 118 | missing_dependency: 110, network_marked: 8 |
| scripts audited (one instrumented run each, 45 s timeout) | 98 | seed 0, metric auto; details in `run_results.json` |

## 2. Run outcomes

| status | scripts | meaning |
|---|---|---|
| ok_metric | 24 | ran to completion, a supported metric was observed |
| ok_no_metric | 9 | ran to completion, no supported metric call observed |
| missing_data | 25 | ran until a data file was not found (tried script dir and repository root) |
| missing_dependency | 22 | failed on an import that is not installed on the audit machine |
| runtime_error | 17 | failed inside library/user code (API drift, missing column, ...) |
| timeout | 1 | killed after 45 s (process tree terminated) |

- analysable scripts (at least one fit event and one evaluation call): **31** in 22 repositories
- flagged scripts: **14** in 9 repositories (22 defect instances)
- clean analysable scripts: **17**
- counterfactual quantification completed (`q_status == "ok"`) for 10 of the 14 flagged scripts: 7 returned a numeric counterfactual Delta and 3 completed with no numeric Delta (`inflation_total.mean` is null); 4 failed (missing data file, crash after the run, or timeout)

## 3. Manual adjudication of flagged scripts

Every script flagged by PipeAudit in the R-stratum prescreen was read by a human adjudicator (source + data). A flagged fit event counts as a true positive (TP) when the rows it consumed are rows on which the script itself computes a reported evaluation metric. It is TP-dup when the overlap exists only because the data set contains feature rows that are identical between the training and the evaluation split (no code-level leakage). It is FP when the overlap is an artefact of the tool's global evaluation-set definition. Scripts with no held-out rows at all are outside the contamination criterion and are listed as known misses.

| verdict | scripts | repositories | defect instances |
|---|---|---|---|
| TP | 2 | 2 | 3 |
| TP-dup | 10 | 7 | 13 |
| FP | 2 | 1 | 6 |

| repository | script | defects | flagged operator(s) | rows touched | hit | metric | Delta_cf (quantify) | verdict | note |
|---|---|---|---|---|---|---|---|---|---|
| Kanjo-Elkamira-Ndi/Churn-Prediction-Model-Lab-2- | `decision tree.py` | 2 | StandardScaler L37 (full_data_scaling); DecisionTreeClassifier L41 (full_data_model_fit) | 2000 | hash | roc_auc 0.4825 | ok / - | **TP** | The script splits by time period (first 2,000 rows train, rest test) and scores the test set correctly at line 55, but then 'evaluates on Year 2' with year2_data = data_set.iloc[:4000] (line 59) and calls predict / predict_proba on it (lines 67-68). |
| Kanjo-Elkamira-Ndi/Churn-Prediction-Model-Lab-2- | `decision2.py` | 3 | StandardScaler L39 (full_data_scaling); StandardScaler L40 (full_data_scaling); DecisionTreeClassifier L72 (full_data_model_fit) | 1000, 2000 | hash | accuracy 0.4776 | ok / - | **FP** | Rolling-origin (walk-forward) evaluation: the year blocks are disjoint (divide_into_years, chunks of 2,000 rows); |
| Kanjo-Elkamira-Ndi/Churn-Prediction-Model-Lab-2- | `model2.py` | 3 | StandardScaler L40 (full_data_scaling); StandardScaler L41 (full_data_scaling); LogisticRegression L72 (full_data_model_fit) | 1000, 2000 | hash | accuracy 0.5041 | ok / - | **FP** | Same structure as decision2.py: walk-forward evaluation over disjoint year blocks (train year 1 -> score year 2; |
| yashrajagawane/multiple-disease-prediction-system | `train_heart_model.py` | 2 | StandardScaler L40 (full_data_scaling); RandomForestClassifier L45 (full_data_model_fit) | 1 | hash | - - | error / - | **TP-dup** | One test row (of ~184) has the same feature values as a training row in heart.csv (0 fully duplicated rows, so the duplicate differs only in the target column). |
| yashrajagawane/multiple-disease-prediction-system | `train_liver_model.py` | 2 | StandardScaler L54 (full_data_scaling); GradientBoostingClassifier L67 (full_data_model_fit) | 68 | hash | - - | error / - | **TP-dup** | 68 unique feature rows of the test split coincide with training rows; |
| uzumstanley/ML-Based-House-House-Price-Prediction-Web-App | `MultipleLinearRegression3dcode-1 - app.py` | 1 | LinearRegression L38 (full_data_model_fit) | 1202 | hash | r2 0.5562 | ok / -0.000905 | **TP-dup** | Counterfactual inflation is negligible (Delta = -0.0009), consistent with duplicated predictor rows rather than a leaky transform. |
| bhanukumardev/health-symptom-predictor | `ml-model/src/train.py` | 1 | RandomForestClassifier L91 (full_data_model_fit) | 1 | hash | accuracy 0.6667 | ok / -0.333333 | **TP-dup** | one of the three test rows duplicates a training row, so removing 'evaluation rows' from the fit changes accuracy from 2/3 to 1.0 (Delta = -0.333) on a three-row test set. |
| emirhanai/Classification-thanks-to-the-SVM-model-with-7-years-of-ozone-data-with-Machine-Learning | `svm-ozone-linear.py` | 1 | SVC L42 (full_data_model_fit) | 1 | hash | - - | error / - | **TP-dup** | One test row coincides with a training row on the feature subset used (ozone-data.csv has no fully duplicated rows). |
| emirhanai/Classification-thanks-to-the-SVM-model-with-7-years-of-ozone-data-with-Machine-Learning | `svm-ozone-rbf.py` | 2 | PCA L29 (full_data_decomposition); SVC L39 (full_data_model_fit) | 1 | hash | - - | error / - | **TP-dup** | Same single duplicated row as svm-ozone-linear.py. |
| Aj230910/house-price-prediction-linear-regression | `train_model.py` | 1 | LinearRegression L40 (full_data_model_fit) | 1784 | hash | r2 0.5090 | ok / 0.012763 | **TP-dup** | The three predictors (bedrooms, bathrooms, sqft_living) are coarse: 84% of the 21,613 rows sit in duplicate feature groups and 1,784 distinct feature vectors occur in both splits. |
| xdityx/Churn-Mlops-System | `models/train_baseline.py` | 1 | LogisticRegression L71 (full_data_model_fit) | 15 | hash | roc_auc 0.8359 | ok / -0.000075 | **TP-dup** | After preprocessing, 15 transformed test rows equal transformed training rows because the raw feature matrix has 40 duplicated rows (the public telco-churn data contains exact feature duplicates). |
| JAYASIMMA/Student_performance_Prediction | `Decision Tree/desicion_classifier.py` | 1 | DecisionTreeClassifier L29 (full_data_model_fit) | 4 | hash | accuracy 0.9500 | ok / 0.000000 | **TP-dup** | 4 of the 16 test rows duplicate training rows in an 80-row data set (few discrete features). |
| JAYASIMMA/Student_performance_Prediction | `Logistic_regression/Logistic_reg.py` | 1 | LogisticRegression L29 (full_data_model_fit) | 4 | hash | accuracy 0.9500 | ok / 0.000000 | **TP-dup** | same 4 duplicated test rows. |
| manimozhijeganathan-art/Student-Performance-Prediction-ML | `student_performance.py` | 1 | SimpleImputer L37 (full_data_imputation) | 1269 | hash | r2 0.7712 | ok / -0.000002 | **TP** | SimpleImputer(strategy='mean') is fitted on the full 6,607-row feature matrix before train_test_split (line 37), so the test rows (1,269) enter the imputation statistics that are then applied to the training data. |

### Flagged defect families (instances)

| family | instances |
|---|---|
| full_data_model_fit | 13 |
| full_data_scaling | 7 |
| full_data_decomposition | 1 |
| full_data_imputation | 1 |

### Known misses (no held-out split; outside the contamination criterion)

- `evgpat/streamlit_demo` :: `model.py` - No held-out set at all: fit_and_save_model(X_df, y_df) fits a RandomForest on all rows and prints accuracy_score(model.predict(X_df), y_df) on the same rows ('Model accuracy is 0.945').
- `BlueRingsLabs/no-shortcuts` :: `part-1-foundations/02-linear-algebra/labs/lab_02_3_least_squares.py` - Teaching lab that compares four least-squares solvers and prints training R^2 (score(X_raw, y) after fit(X_raw, y));

## 4. Clean analysable scripts

| repository | script | status | metric |
|---|---|---|---|
| BlueRingsLabs/no-shortcuts | `part-3-classical-ml/17-linear-models/labs/lab_17_4_softmax.py` | ok_metric | accuracy 0.9890 |
| Akajiaku11/Air-Quality-Prediction-Model | `Air Quality Prediction.py` | ok_metric | mae 50.0066 |
| BlueRingsLabs/no-shortcuts | `part-3-classical-ml/18-evaluation/labs/lab_18_3_calibration.py` | runtime_error | - - |
| DeepmindHub/python- | `Ensembled Machine Learning.py` | runtime_error | - - |
| ramandeeprimpy29-rgb/FraudShield | `train_model.py` | ok_metric | roc_auc 0.9248 |
| sudhanvalabs/mlship | `examples/sklearn_example.py` | ok_metric | accuracy 0.8600 |
| Kanjo-Elkamira-Ndi/Churn-Prediction-Model-Lab-2- | `model.py` | ok_metric | roc_auc 0.5192 |
| evgpat/streamlit_demo | `model.py` | ok_metric | accuracy 0.9452 |
| yashrajagawane/multiple-disease-prediction-system | `train_kidney_model.py` | missing_data | - - |
| yashrajagawane/multiple-disease-prediction-system | `train_breast_cancer_model.py` | missing_data | - - |
| malhotrabhavyajot/Diabetes_Prediction-Data-Mining-Project | `Decision_Tree_python.py` | ok_metric | accuracy 0.8718 |
| saksham-AI500/customer-churn-prediction | `src/train.py` | ok_metric | roc_auc 0.8355 |
| Saurabh8227/diabetes-risk-prediction | `06_tuning_explainability.py` | ok_metric | roc_auc 0.8265 |
| Rishika-N07/diabetes-prediction | `main.py` | ok_metric | accuracy 0.7078 |
| justMouad/customer-churn-analysis | `customer_churn_analysis.py` | ok_metric | roc_auc 0.8317 |
| Kamalishreenethra/X-EDU | `student_ai_project/main.py` | ok_metric | accuracy 0.9114 |
| Kavinesh-ai/Student-Performance-Prediction-ML-Project- | `Studentperformance.py` | ok_metric | r2 1.0000 |

## 5. Limitations

- The prescreen is a pilot, not the final R stratum: 16 application-oriented queries, 335 pinned repositories, 98 candidate scripts, 31 analysable scripts. It is not a random sample of public ML code and prevalence must not be extrapolated beyond this frame.
- The audit machine had scikit-learn, imbalanced-learn, numpy, pandas, scipy, matplotlib, seaborn, joblib installed; 22 of the 98 scripts were skipped for missing dependencies (torch, xgboost, lightgbm, statsmodels, old sklearn APIs), and 25 hit missing data files (21 of the 25 missing_data scripts were excluded from the analysable set while 4 emitted a fit-and-evaluation pair before failing on a later file).
- Each script was run once with seed 0 (`PIPE_AUDIT_SEED=0`); scripts with unseeded randomness give slightly different metric values between runs.
- A 45 s wall-clock timeout per script excludes heavy cross-validation labs (1 script in the reported run). Timeouts are load-dependent, so the audited/analysable counts can move by one or two scripts between re-runs on a loaded machine.
- Row identity for pandas inputs relies on content hashes. Identical feature rows between the training and the evaluation split (common in coarse tabular data such as house prices or student scores) are reported as overlap although the pipeline code is correct; this is classified as TP-dup, not as code leakage. Content hashes are not comparable across different feature spaces, so a transform applied to a different feature block than the one used by the model is not matched.
- The evaluation-row set is the union over the whole run. In rolling-origin / walk-forward workflows (year 2 is the test block of the year-1 model and the training block of the year-2 model) the training rows of a later model legitimately include rows that an earlier model was evaluated on; such scripts are flagged as false positives (2 scripts in this pilot).
- In-sample diagnostic predictions (`score(X_train, y_train)` next to a held-out evaluation) are excluded from the evaluation set; scripts that never hold out data (fit and score on exactly the same rows) are therefore not reported as contaminated (2 scripts in this pilot, listed under known misses). They are an evaluation-validity defect rather than test-set leakage.
- No per-script ground truth exists before adjudication: every flagged script was read by one adjudicator; the verdicts and reasons are shipped in `adjudication.json` for re-checking.

