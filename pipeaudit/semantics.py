"""Operator semantics registry.

Each entry declares how an estimator or transformer consumes rows when it is
fitted.  The front end uses the registry for static candidate generation, the
ledger uses it to decide which classes to instrument, and the counterfactual
engine uses it to label defects with a leakage family.

`family is None` marks a row-wise / statistics-free operator (e.g. Normalizer,
Binarizer): it is still instrumented so that row identities propagate through
its `transform`, but a fit on full data is never reported as leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class OpSpec:
    name: str
    module: str
    family: Optional[str] = None  # None -> row-wise / statistics-free operator

    @property
    def leak_capable(self) -> bool:
        return self.family is not None


FAMILY_LABELS = {
    "full_data_feature_selection": "Full-data feature selection",
    "full_data_scaling": "Full-data feature scaling / binning",
    "full_data_decomposition": "Full-data decomposition / projection",
    "full_data_imputation": "Full-data imputation",
    "target_encoding": "Full-data target / categorical encoding",
    "pre_split_resampling": "Resampling / oversampling before splitting",
    "duplicate_rows": "Duplicate / resampled rows shared with evaluation set",
    "temporal_shuffle": "Temporal shuffling (experimental, static heuristic)",
    "full_data_model_fit": "Model fitted on evaluation rows (test peeking)",
    "unregistered_operator": "Unregistered operator",
}

# Severity is the default used by the CI gate (`--fail-on`).  It encodes how
# directly a family can inflate a reported score; it is not a probability.
SEVERITY = {
    "full_data_feature_selection": "high",
    "target_encoding": "high",
    "pre_split_resampling": "high",
    "duplicate_rows": "high",
    "full_data_model_fit": "high",
    "temporal_shuffle": "medium",
    "full_data_scaling": "medium",
    "full_data_decomposition": "medium",
    "full_data_imputation": "medium",
    "unregistered_operator": "medium",
}

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}

# Families for which a `refit on training rows only` repair can be expressed as
# a local AST rewrite of the fit arguments.
REPAIRABLE_FAMILIES = {
    "full_data_feature_selection",
    "full_data_scaling",
    "full_data_decomposition",
    "full_data_imputation",
    "target_encoding",
    "full_data_model_fit",
}

REGISTRY: dict[str, OpSpec] = {}


def _add(module: str, names, family: Optional[str]) -> None:
    for n in names:
        REGISTRY[n] = OpSpec(name=n, module=module, family=family)


# ---- full-data scaling / binning (statistics read from fitted rows) --------
_add(
    "sklearn.preprocessing",
    [
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "KBinsDiscretizer",
    ],
    "full_data_scaling",
)

# ---- full-data decomposition / projection ---------------------------------
_add(
    "sklearn.decomposition",
    ["PCA", "TruncatedSVD"],
    "full_data_decomposition",
)

# ---- row-wise, statistics-free transformers (tagged, never flagged) --------
_add(
    "sklearn.preprocessing",
    ["Normalizer", "Binarizer", "PolynomialFeatures", "FunctionTransformer", "SplineTransformer"],
    None,
)

# ---- imputation ------------------------------------------------------------
_add(
    "sklearn.impute",
    ["SimpleImputer", "KNNImputer", "IterativeImputer"],
    "full_data_imputation",
)

# ---- feature selection ------------------------------------------------------
_add(
    "sklearn.feature_selection",
    [
        "SelectKBest",
        "SelectPercentile",
        "SelectFpr",
        "SelectFdr",
        "SelectFwe",
        "SelectFromModel",
        "RFE",
        "RFECV",
        "VarianceThreshold",
        "SequentialFeatureSelector",
        "GenericUnivariateSelect",
    ],
    "full_data_feature_selection",
)

# ---- encoders ---------------------------------------------------------------
_add(
    "sklearn.preprocessing",
    ["OneHotEncoder", "OrdinalEncoder", "TargetEncoder", "LabelEncoder"],
    "target_encoding",
)

# ---- predictive estimators (normal on train; leaking when fit sees eval rows)
_add(
    "sklearn.linear_model",
    [
        "LogisticRegression",
        "LinearRegression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "SGDClassifier",
        "SGDRegressor",
    ],
    "full_data_model_fit",
)
_add("sklearn.svm", ["SVC", "SVR", "LinearSVC"], "full_data_model_fit")
_add(
    "sklearn.neighbors",
    ["KNeighborsClassifier", "KNeighborsRegressor"],
    "full_data_model_fit",
)
_add(
    "sklearn.ensemble",
    [
        "RandomForestClassifier",
        "RandomForestRegressor",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
        "GradientBoostingClassifier",
        "GradientBoostingRegressor",
        "HistGradientBoostingClassifier",
        "HistGradientBoostingRegressor",
        "AdaBoostClassifier",
        "BaggingClassifier",
    ],
    "full_data_model_fit",
)
_add(
    "sklearn.tree",
    ["DecisionTreeClassifier", "DecisionTreeRegressor"],
    "full_data_model_fit",
)
_add("sklearn.naive_bayes", ["GaussianNB", "MultinomialNB"], "full_data_model_fit")
_add(
    "sklearn.neural_network",
    ["MLPClassifier", "MLPRegressor"],
    "full_data_model_fit",
)

# ---- optional resamplers (imbalanced-learn); skipped if not installed -------
_add(
    "imblearn.over_sampling",
    ["RandomOverSampler", "SMOTE", "ADASYN", "BorderlineSMOTE"],
    "pre_split_resampling",
)
_add(
    "imblearn.under_sampling",
    ["RandomUnderSampler", "NearMiss"],
    "pre_split_resampling",
)
_add("imblearn.combine", ["SMOTEENN", "SMOTETomek"], "pre_split_resampling")


def get_spec(name: str) -> Optional[OpSpec]:
    return REGISTRY.get(name)


def register_operator(name: str, module: str, family: Optional[str]) -> None:
    """Register a custom estimator/transformer.

    Parameters
    ----------
    name:
        Class name as written in the audited script, e.g. ``"MyScaler"``.
    module:
        Importable module that defines the class, e.g. ``"my_pkg.preprocessing"``.
    family:
        Leakage family string (see ``FAMILY_LABELS``) or ``None`` for a
        statistics-free / row-wise transformer.
    """
    REGISTRY[name] = OpSpec(name=name, module=module, family=family)


def registry_by_module() -> dict[str, list[OpSpec]]:
    out: dict[str, list[OpSpec]] = {}
    for spec in REGISTRY.values():
        out.setdefault(spec.module, []).append(spec)
    return out


def registry_stats() -> dict[str, int]:
    fam: dict[str, int] = {}
    for spec in REGISTRY.values():
        key = spec.family or "row_wise_safe"
        fam[key] = fam.get(key, 0) + 1
    fam["total"] = len(REGISTRY)
    return fam
