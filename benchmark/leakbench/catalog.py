"""Catalogue of the LeakBench S stratum: 20 data sets x 20 injection patterns.

Every entry is plain metadata so that the manifest written by the generator is
self-contained and the runner never has to re-derive ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data sets (all offline, deterministic given SEED, n <= 1,800)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Dataset:
    id: str
    n: int
    p: int
    n_classes: int
    description: str
    builtin: Optional[str] = None  # sklearn.datasets.load_* name
    synthetic: Optional[dict] = field(default=None)  # make_classification kwargs

    @property
    def loader_import(self) -> str:
        if self.builtin:
            return f"from sklearn.datasets import {self.builtin}"
        return "from sklearn.datasets import make_classification"

    def load_code(self) -> str:
        if self.builtin:
            return (
                f"data = {self.builtin}()\n"
                "X, y = data.data.astype(float), data.target"
            )
        kw = self.synthetic or {}
        order = [
            "n_samples",
            "n_features",
            "n_informative",
            "n_redundant",
            "n_classes",
            "n_clusters_per_class",
            "weights",
            "class_sep",
            "flip_y",
        ]
        parts = [f"{k}={kw[k]!r}" for k in order if k in kw]
        parts.append("random_state=SEED")
        joined = ",\n    ".join(parts)
        return (
            "X, y = make_classification(\n"
            f"    {joined},\n"
            ")\n"
            "X = X.astype(float)"
        )


def _syn(ds_id, n, p, informative, redundant, classes, weights, flip, sep=1.0, cpc=1, desc=""):
    return Dataset(
        id=ds_id,
        n=n,
        p=p,
        n_classes=classes,
        description=desc,
        synthetic=dict(
            n_samples=n,
            n_features=p,
            n_informative=informative,
            n_redundant=redundant,
            n_classes=classes,
            n_clusters_per_class=cpc,
            weights=list(weights),
            class_sep=sep,
            flip_y=flip,
        ),
    )


DATASETS: tuple[Dataset, ...] = (
    Dataset("breast_cancer", 569, 30, 2, "WDBC diagnostic features (binary)", builtin="load_breast_cancer"),
    Dataset("wine", 178, 13, 3, "chemical analysis of wines (3 cultivars)", builtin="load_wine"),
    Dataset("iris", 150, 4, 3, "classic 3-class flower morphometry", builtin="load_iris"),
    Dataset("digits", 1797, 64, 10, "hand-written digits 8x8 (10 classes)", builtin="load_digits"),
    _syn("syn_linear_easy", 240, 12, 6, 2, 2, [0.5, 0.5], 0.02, 1.0, 1, "well-separated binary"),
    _syn("syn_linear_hard", 240, 12, 4, 0, 2, [0.5, 0.5], 0.15, 0.6, 1, "noisy binary, weak signal"),
    _syn("syn_highdim", 180, 40, 8, 0, 2, [0.5, 0.5], 0.08, 0.7, 1, "p >> n signal, feature selection matters"),
    _syn("syn_highdim_sparse", 200, 36, 6, 2, 3, [0.4, 0.35, 0.25], 0.05, 1.0, 1, "wide 3-class"),
    _syn("syn_imbalanced_binary", 320, 10, 5, 2, 2, [0.85, 0.15], 0.03, 1.0, 1, "85/15 binary"),
    _syn("syn_imbalanced_multi", 300, 14, 6, 2, 3, [0.6, 0.3, 0.1], 0.03, 1.0, 1, "60/30/10 3-class"),
    _syn("syn_multiclass_4", 280, 16, 6, 2, 4, [0.25] * 4, 0.05, 1.0, 1, "balanced 4-class"),
    _syn("syn_multiclass_5", 250, 20, 8, 3, 5, [0.2] * 5, 0.03, 1.2, 1, "balanced 5-class"),
    _syn("syn_noisy", 260, 18, 5, 1, 2, [0.5, 0.5], 0.25, 1.0, 1, "25% label noise"),
    _syn("syn_small_sample", 90, 8, 4, 2, 2, [0.5, 0.5], 0.05, 1.0, 1, "n=90 stress case"),
    _syn("syn_small_p", 200, 5, 3, 1, 2, [0.5, 0.5], 0.05, 1.0, 1, "only 5 features"),
    _syn("syn_wide_p", 160, 40, 10, 3, 2, [0.5, 0.5], 0.05, 1.0, 1, "wide binary"),
    _syn("syn_overlap", 220, 10, 3, 0, 2, [0.5, 0.5], 0.05, 0.3, 1, "strongly overlapping classes"),
    _syn("syn_clusters", 300, 16, 6, 2, 3, [0.34, 0.33, 0.33], 0.03, 1.0, 3, "3 clusters per class"),
    _syn("syn_weak_imbalanced", 360, 24, 4, 2, 2, [0.9, 0.1], 0.05, 0.8, 1, "90/10 binary, many irrelevant features"),
    _syn("syn_medium", 400, 20, 8, 4, 2, [0.5, 0.5], 0.02, 1.5, 1, "large easy binary"),
)

assert len(DATASETS) == 20, len(DATASETS)


# ---------------------------------------------------------------------------
# Injection patterns
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pattern:
    id: str
    name: str
    family: str  # headline leakage family (label of the primary defect)
    macro: str  # preprocessing | resampling | peeking
    expected: tuple  # ((operator, family), ...) confirmed defects, one per fit event
    static_candidates: int  # candidates the AST front end should emit
    repair: str  # auto | none | partial
    magnitude_reference: str  # clean_script | not_comparable
    description: str


_PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        "P01", "scaler_full_fit", "full_data_scaling", "preprocessing",
        (("StandardScaler", "full_data_scaling"),), 1, "auto", "clean_script",
        "StandardScaler fitted on X before the train/test split",
    ),
    Pattern(
        "P02", "minmax_full_fit", "full_data_scaling", "preprocessing",
        (("MinMaxScaler", "full_data_scaling"),), 1, "auto", "clean_script",
        "MinMaxScaler fitted on X before the split",
    ),
    Pattern(
        "P03", "scaler_fit_transform_pre_split", "full_data_scaling", "preprocessing",
        (("StandardScaler", "full_data_scaling"),), 1, "none", "clean_script",
        "StandardScaler.fit_transform(X) computed before the split",
    ),
    Pattern(
        "P04", "robust_full_fit", "full_data_scaling", "preprocessing",
        (("RobustScaler", "full_data_scaling"),), 1, "auto", "clean_script",
        "RobustScaler fitted on X before the split",
    ),
    Pattern(
        "P05", "imputer_full_fit", "full_data_imputation", "preprocessing",
        (("SimpleImputer", "full_data_imputation"),), 1, "auto", "clean_script",
        "median SimpleImputer fitted on the full (NaN-injected) matrix",
    ),
    Pattern(
        "P06", "imputer_fit_transform_pre_split", "full_data_imputation", "preprocessing",
        (("SimpleImputer", "full_data_imputation"),), 1, "none", "clean_script",
        "mean SimpleImputer.fit_transform(X) computed before the split",
    ),
    Pattern(
        "P07", "selectk_full_fit", "full_data_feature_selection", "preprocessing",
        (("SelectKBest", "full_data_feature_selection"),), 1, "auto", "clean_script",
        "SelectKBest(f_classif) fitted on all labels before the split",
    ),
    Pattern(
        "P08", "variance_threshold_full_fit", "full_data_feature_selection", "preprocessing",
        (("VarianceThreshold", "full_data_feature_selection"),), 1, "auto", "clean_script",
        "unsupervised VarianceThreshold fitted on all rows before the split",
    ),
    Pattern(
        "P09", "select_from_model_full_fit", "full_data_feature_selection", "preprocessing",
        (("SelectFromModel", "full_data_feature_selection"),
         ("LogisticRegression", "full_data_model_fit")),
        1, "auto", "clean_script",
        "SelectFromModel(LogisticRegression) fitted on all rows (nested estimator also sees eval rows)",
    ),
    Pattern(
        "P10", "onehot_full_fit", "target_encoding", "preprocessing",
        (("OneHotEncoder", "target_encoding"),), 1, "auto", "clean_script",
        "OneHotEncoder fitted on the full categorical matrix",
    ),
    Pattern(
        "P11", "target_encoder_full_fit", "target_encoding", "preprocessing",
        (("TargetEncoder", "target_encoding"),), 1, "auto", "clean_script",
        "TargetEncoder fitted on (X, y) of all rows",
    ),
    Pattern(
        "P12", "knn_imputer_full_fit", "full_data_imputation", "preprocessing",
        (("KNNImputer", "full_data_imputation"),), 1, "auto", "clean_script",
        "KNNImputer fitted on the full (NaN-injected) matrix",
    ),
    Pattern(
        "P13", "peeking_model_fit_on_full", "full_data_model_fit", "peeking",
        (("LogisticRegression", "full_data_model_fit"),), 1, "none", "clean_script",
        "classifier fitted on the transformed full data set, then evaluated on the test rows",
    ),
    Pattern(
        "P14", "pipeline_fit_full", "full_data_scaling", "preprocessing",
        (("StandardScaler", "full_data_scaling"),
         ("LogisticRegression", "full_data_model_fit")),
        2, "auto", "clean_script",
        "make_pipeline(StandardScaler, LogisticRegression).fit(X, y)",
    ),
    Pattern(
        "P15", "pipeline_selectk_full", "full_data_scaling", "preprocessing",
        (("StandardScaler", "full_data_scaling"),
         ("SelectKBest", "full_data_feature_selection"),
         ("LogisticRegression", "full_data_model_fit")),
        3, "auto", "clean_script",
        "make_pipeline(StandardScaler, SelectKBest, LogisticRegression).fit(X, y)",
    ),
    Pattern(
        "P16", "oversample_before_split", "duplicate_rows", "resampling",
        (("StandardScaler", "duplicate_rows"),
         ("LogisticRegression", "duplicate_rows")),
        2, "none", "not_comparable",
        "minority rows duplicated with replacement before train_test_split",
    ),
    Pattern(
        "P17", "duplicate_test_rows_into_train", "duplicate_rows", "resampling",
        (("StandardScaler", "duplicate_rows"),
         ("LogisticRegression", "duplicate_rows")),
        2, "none", "clean_script",
        "copies of 50% of the test rows appended to the training set after the split",
    ),
    Pattern(
        "P18", "pca_full_fit", "full_data_decomposition", "preprocessing",
        (("PCA", "full_data_decomposition"),), 1, "none", "clean_script",
        "PCA fitted on the scaled full data set before the split",
    ),
    Pattern(
        "P19", "helper_function_full_fit", "full_data_feature_selection", "preprocessing",
        (("SelectKBest", "full_data_feature_selection"),),
        0, "none", "clean_script",
        "SelectKBest fitted inside a helper function body (opaque to the AST pass)",
    ),
    Pattern(
        "P20", "compound_scaler_selector_full", "full_data_scaling", "preprocessing",
        (("StandardScaler", "full_data_scaling"),
         ("SelectKBest", "full_data_feature_selection")),
        2, "auto", "clean_script",
        "two defects on index-split data: scaler and selector both fitted on all rows",
    ),
)

PATTERNS: tuple[Pattern, ...] = tuple(sorted(_PATTERNS, key=lambda p: p.id))
assert len(PATTERNS) == 20, len(PATTERNS)
PATTERN_BY_NAME = {p.name: p for p in PATTERNS}
DATASET_BY_ID = {d.id: d for d in DATASETS}

MACRO_LABELS = {
    "preprocessing": "preprocessing on full data (statistics of evaluation rows reach model fitting)",
    "resampling": "resampling / duplication before splitting (rows shared between train and eval)",
    "peeking": "model fitted on evaluation rows (test peeking)",
}
