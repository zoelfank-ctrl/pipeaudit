"""Script templates for the 20 LeakBench S-layer injection patterns.

Every pattern renders two scripts for a given data set:

* ``leaky`` -- the pipeline with the injected defect, and
* ``clean`` -- the repaired idiom (defect-free control, stratum E).

Scripts are standalone (``python leaky.py`` prints the metric), read the data
seed from ``PIPE_AUDIT_SEED``, and are written in the style of public ML
tutorial / repository code (``train_test_split``, ``make_pipeline``).
"""

from __future__ import annotations

from typing import Callable

from .catalog import Dataset

COMMON_IMPORTS = (
    "from sklearn.linear_model import LogisticRegression",
    "from sklearn.metrics import roc_auc_score",
    "from sklearn.model_selection import train_test_split",
)

SPLIT = (
    "X_train, X_test, y_train, y_test = train_test_split(\n"
    "    X, y, test_size=0.3, random_state=SEED, stratify=y\n"
    ")"
)

CLF = "LogisticRegression(max_iter=2000, random_state=0)"


def _k(ds: Dataset) -> int:
    return max(1, min(10, ds.p // 2))


def _n_pca(ds: Dataset) -> int:
    return max(1, min(10, ds.p - 1))


def _score_expr(ds: Dataset, y_true: str = "y_test") -> str:
    if ds.n_classes == 2:
        return f"roc_auc_score({y_true}, proba[:, 1])"
    return f'roc_auc_score({y_true}, proba, multi_class="ovr")'


def _tail(ds: Dataset, fit_X: str, pred_X: str, y_fit: str = "y_train", y_true: str = "y_test") -> str:
    return (
        f"clf = {CLF}.fit({fit_X}, {y_fit})\n"
        f"proba = clf.predict_proba({pred_X})\n"
        f"score = {_score_expr(ds, y_true)}\n"
        'print(f"seed={SEED} roc_auc={score:.4f}")'
    )


def _assemble(ds: Dataset, imports, doc: str, body: str) -> str:
    lines = ['"""LeakBench S-layer case: {}."""'.format(doc), "import os", "", "import numpy as np"]
    lines += sorted(set(list(imports) + [ds.loader_import]))
    lines += ["", 'SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))', "", ds.load_code(), ""]
    lines += body.strip("\n").splitlines()
    return "\n".join(lines) + "\n"


def _doc(pattern_name: str, clean: bool) -> str:
    kind = "clean control" if clean else f"injected pattern {pattern_name}"
    return kind


def _nan_block() -> str:
    return (
        "rng = np.random.RandomState(SEED + 11)\n"
        "X = X.copy()\n"
        "X[rng.rand(*X.shape) < 0.10] = np.nan"
    )


def _categories_block() -> str:
    return (
        "def to_categories(A):\n"
        "    edges = np.quantile(A, np.linspace(0.1, 0.9, 9), axis=0)\n"
        "    out = np.zeros_like(A)\n"
        "    for t in edges:\n"
        "        out += (A > t)\n"
        "    return out.astype(float)\n"
        "\n"
        "X = to_categories(X)"
    )


# ---------------------------------------------------------------------------
# P01-P04: full-data scaling
# ---------------------------------------------------------------------------
def _scaler_like(ds: Dataset, clean: bool, cls: str, pattern: str) -> str:
    fit_X = "X_train" if clean else "X"
    body = f"""
{SPLIT}

scaler = {cls}().fit({fit_X})
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, "X_train_s", "X_test_s")}
"""
    imp = ("from sklearn.preprocessing import " + cls,)
    return _assemble(ds, COMMON_IMPORTS + imp, _doc(pattern, clean), body)


def r_scaler_full_fit(ds, clean):
    return _scaler_like(ds, clean, "StandardScaler", "P01 scaler_full_fit")


def r_minmax_full_fit(ds, clean):
    return _scaler_like(ds, clean, "MinMaxScaler", "P02 minmax_full_fit")


def r_robust_full_fit(ds, clean):
    return _scaler_like(ds, clean, "RobustScaler", "P04 robust_full_fit")


def r_scaler_fit_transform_pre_split(ds, clean):
    imp = ("from sklearn.preprocessing import StandardScaler",)
    if clean:
        body = f"""
{SPLIT}

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, "X_train_s", "X_test_s")}
"""
    else:
        body = f"""
X_scaled = StandardScaler().fit_transform(X)

{SPLIT.replace("X, y,", "X_scaled, y,")}

{_tail(ds, "X_train", "X_test")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P03 scaler_fit_transform_pre_split", clean), body)


# ---------------------------------------------------------------------------
# P05, P06, P12: full-data imputation
# ---------------------------------------------------------------------------
def r_imputer_full_fit(ds, clean):
    imp = ("from sklearn.impute import SimpleImputer", "from sklearn.preprocessing import StandardScaler")
    fit_X = "X_train" if clean else "X"
    body = f"""
{_nan_block()}

{SPLIT}

imputer = SimpleImputer(strategy="median").fit({fit_X})
X_train_i = imputer.transform(X_train)
X_test_i = imputer.transform(X_test)

scaler = StandardScaler().fit(X_train_i)
X_train_f = scaler.transform(X_train_i)
X_test_f = scaler.transform(X_test_i)

{_tail(ds, "X_train_f", "X_test_f")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P05 imputer_full_fit", clean), body)


def r_imputer_fit_transform_pre_split(ds, clean):
    imp = ("from sklearn.impute import SimpleImputer", "from sklearn.preprocessing import StandardScaler")
    if clean:
        body = f"""
{_nan_block()}

{SPLIT}

imputer = SimpleImputer(strategy="mean").fit(X_train)
X_train_i = imputer.transform(X_train)
X_test_i = imputer.transform(X_test)

scaler = StandardScaler().fit(X_train_i)
X_train_f = scaler.transform(X_train_i)
X_test_f = scaler.transform(X_test_i)

{_tail(ds, "X_train_f", "X_test_f")}
"""
    else:
        body = f"""
{_nan_block()}

X_imputed = SimpleImputer(strategy="mean").fit_transform(X)

{SPLIT.replace("X, y,", "X_imputed, y,")}

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, "X_train_s", "X_test_s")}
"""
    return _assemble(
        ds, COMMON_IMPORTS + imp, _doc("P06 imputer_fit_transform_pre_split", clean), body
    )


def r_knn_imputer_full_fit(ds, clean):
    imp = ("from sklearn.impute import KNNImputer", "from sklearn.preprocessing import StandardScaler")
    fit_X = "X_train" if clean else "X"
    body = f"""
{_nan_block()}

{SPLIT}

imputer = KNNImputer(n_neighbors=5).fit({fit_X})
X_train_i = imputer.transform(X_train)
X_test_i = imputer.transform(X_test)

scaler = StandardScaler().fit(X_train_i)
X_train_f = scaler.transform(X_train_i)
X_test_f = scaler.transform(X_test_i)

{_tail(ds, "X_train_f", "X_test_f")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P12 knn_imputer_full_fit", clean), body)


# ---------------------------------------------------------------------------
# P07-P09, P15, P19, P20: full-data feature selection
# ---------------------------------------------------------------------------
def _selected_tail(ds, stage: str) -> str:
    """Train-only scaler after a selection stage + classifier tail."""
    return f"""scaler = StandardScaler().fit(X_train_{stage})
X_train_f = scaler.transform(X_train_{stage})
X_test_f = scaler.transform(X_test_{stage})

{_tail(ds, "X_train_f", "X_test_f")}"""


def r_selectk_full_fit(ds, clean):
    imp = (
        "from sklearn.feature_selection import SelectKBest, f_classif",
        "from sklearn.preprocessing import StandardScaler",
    )
    k = _k(ds)
    fit_X, fit_y = ("X_train", "y_train") if clean else ("X", "y")
    body = f"""
{SPLIT}

selector = SelectKBest(f_classif, k={k}).fit({fit_X}, {fit_y})
X_train_s = selector.transform(X_train)
X_test_s = selector.transform(X_test)

{_selected_tail(ds, "s")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P07 selectk_full_fit", clean), body)


def r_variance_threshold_full_fit(ds, clean):
    imp = (
        "from sklearn.feature_selection import VarianceThreshold",
        "from sklearn.preprocessing import StandardScaler",
    )
    fit_X = "X_train" if clean else "X"
    body = f"""
{SPLIT}

selector = VarianceThreshold(threshold=0.01).fit({fit_X})
X_train_s = selector.transform(X_train)
X_test_s = selector.transform(X_test)

{_selected_tail(ds, "s")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P08 variance_threshold_full_fit", clean), body)


def r_select_from_model_full_fit(ds, clean):
    imp = (
        "from sklearn.feature_selection import SelectFromModel",
        "from sklearn.preprocessing import StandardScaler",
    )
    if clean:
        fit_block = (
            "selector = SelectFromModel(LogisticRegression(max_iter=2000, random_state=0)).fit(\n"
            "    X_train_s, y_train\n"
            ")"
        )
    else:
        fit_block = (
            "X_all_s = scaler.transform(X)\n"
            "selector = SelectFromModel(LogisticRegression(max_iter=2000, random_state=0)).fit(\n"
            "    X_all_s, y\n"
            ")"
        )
    body = f"""
{SPLIT}

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{fit_block}
X_train_f = selector.transform(X_train_s)
X_test_f = selector.transform(X_test_s)

{_tail(ds, "X_train_f", "X_test_f")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P09 select_from_model_full_fit", clean), body)


# ---------------------------------------------------------------------------
# P10, P11: full-data encoding on categorical features
# ---------------------------------------------------------------------------
def r_onehot_full_fit(ds, clean):
    imp = ("from sklearn.preprocessing import OneHotEncoder",)
    fit_X = "X_train" if clean else "X"
    body = f"""
{_categories_block()}

{SPLIT}

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit({fit_X})
X_train_e = encoder.transform(X_train)
X_test_e = encoder.transform(X_test)

{_tail(ds, "X_train_e", "X_test_e")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P10 onehot_full_fit", clean), body)


def r_target_encoder_full_fit(ds, clean):
    imp = ("from sklearn.preprocessing import TargetEncoder",)
    fit_X, fit_y = ("X_train", "y_train") if clean else ("X", "y")
    body = f"""
{_categories_block()}

{SPLIT}

encoder = TargetEncoder(random_state=0).fit({fit_X}, {fit_y})
X_train_e = encoder.transform(X_train)
X_test_e = encoder.transform(X_test)

{_tail(ds, "X_train_e", "X_test_e")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P11 target_encoder_full_fit", clean), body)


# ---------------------------------------------------------------------------
# P13: model fitted on the evaluation rows (test peeking)
# ---------------------------------------------------------------------------
def r_peeking_model_fit_on_full(ds, clean):
    imp = ("from sklearn.preprocessing import StandardScaler",)
    fit_view = "X_train_s" if clean else "scaler.transform(X)"
    y_fit = "y_train" if clean else "y"
    body = f"""
{SPLIT}

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, fit_view, "X_test_s", y_fit=y_fit)}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P13 peeking_model_fit_on_full", clean), body)


# ---------------------------------------------------------------------------
# P14, P15: Pipeline fitted on the full data set
# ---------------------------------------------------------------------------
def r_pipeline_fit_full(ds, clean):
    imp = (
        "from sklearn.pipeline import make_pipeline",
        "from sklearn.preprocessing import StandardScaler",
    )
    fit_X, fit_y = ("X_train", "y_train") if clean else ("X", "y")
    body = f"""
{SPLIT}

pipeline = make_pipeline(StandardScaler(), {CLF})
pipeline.fit({fit_X}, {fit_y})

proba = pipeline.predict_proba(X_test)
"""
    if ds.n_classes == 2:
        body += "score = roc_auc_score(y_test, proba[:, 1])\n"
    else:
        body += 'score = roc_auc_score(y_test, proba, multi_class="ovr")\n'
    body += 'print(f"seed={SEED} roc_auc={score:.4f}")'
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P14 pipeline_fit_full", clean), body)


def r_pipeline_selectk_full(ds, clean):
    imp = (
        "from sklearn.feature_selection import SelectKBest, f_classif",
        "from sklearn.pipeline import make_pipeline",
        "from sklearn.preprocessing import StandardScaler",
    )
    k = _k(ds)
    fit_X, fit_y = ("X_train", "y_train") if clean else ("X", "y")
    body = f"""
{SPLIT}

pipeline = make_pipeline(StandardScaler(), SelectKBest(f_classif, k={k}), {CLF})
pipeline.fit({fit_X}, {fit_y})

proba = pipeline.predict_proba(X_test)
"""
    if ds.n_classes == 2:
        body += "score = roc_auc_score(y_test, proba[:, 1])\n"
    else:
        body += 'score = roc_auc_score(y_test, proba, multi_class="ovr")\n'
    body += 'print(f"seed={SEED} roc_auc={score:.4f}")'
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P15 pipeline_selectk_full", clean), body)


# ---------------------------------------------------------------------------
# P16, P17: resampling / duplicated rows
# ---------------------------------------------------------------------------
def r_oversample_before_split(ds, clean):
    imp = ("from sklearn.preprocessing import StandardScaler",)
    if clean:
        # repaired idiom: split first, then oversample the training rows only
        body = f"""
{SPLIT}

rng = np.random.RandomState(SEED + 5)
minority = np.where(y_train == np.bincount(y_train).argmin())[0]
extra = rng.choice(minority, size=len(minority), replace=True)
X_train = np.concatenate([X_train, X_train[extra]])
y_train = np.concatenate([y_train, y_train[extra]])

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, "X_train_s", "X_test_s")}
"""
    else:
        body = f"""
rng = np.random.RandomState(SEED + 5)
minority = np.where(y == np.bincount(y).argmin())[0]
extra = rng.choice(minority, size=len(minority), replace=True)
X = np.concatenate([X, X[extra]])
y = np.concatenate([y, y[extra]])

{SPLIT}

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, "X_train_s", "X_test_s")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P16 oversample_before_split", clean), body)


def r_duplicate_test_rows_into_train(ds, clean):
    imp = ("from sklearn.preprocessing import StandardScaler",)
    dup_block = ""
    if not clean:
        dup_block = """
rng = np.random.RandomState(SEED + 7)
n_dup = int(round(len(X_test) * 0.5))
pick = rng.choice(len(X_test), size=n_dup, replace=False)
X_train = np.vstack([X_train, X_test[pick]])
y_train = np.concatenate([y_train, y_test[pick]])
"""
    body = f"""
{SPLIT}
{dup_block}
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

{_tail(ds, "X_train_s", "X_test_s")}
"""
    return _assemble(
        ds, COMMON_IMPORTS + imp, _doc("P17 duplicate_test_rows_into_train", clean), body
    )


# ---------------------------------------------------------------------------
# P18: full-data decomposition
# ---------------------------------------------------------------------------
def r_pca_full_fit(ds, clean):
    imp = (
        "from sklearn.decomposition import PCA",
        "from sklearn.preprocessing import StandardScaler",
    )
    n = _n_pca(ds)
    fit_X = "X_train_s" if clean else "X_scaled"
    body = f"""
{SPLIT}

scaler = StandardScaler().fit(X_train)
X_scaled = scaler.transform(X)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

pca = PCA(n_components={n}).fit({fit_X})
X_train_p = pca.transform(X_train_s)
X_test_p = pca.transform(X_test_s)

{_tail(ds, "X_train_p", "X_test_p")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P18 pca_full_fit", clean), body)


# ---------------------------------------------------------------------------
# P19: leak inside a helper function (opaque to the static pass)
# ---------------------------------------------------------------------------
def r_helper_function_full_fit(ds, clean):
    imp = (
        "from sklearn.feature_selection import SelectKBest, f_classif",
        "from sklearn.preprocessing import StandardScaler",
    )
    k = _k(ds)
    call_args = "X_train, y_train" if clean else "X, y"
    body = f"""
def build_selector(A, b):
    return SelectKBest(f_classif, k={k}).fit(A, b)

{SPLIT}

selector = build_selector({call_args})
X_train_s = selector.transform(X_train)
X_test_s = selector.transform(X_test)

{_selected_tail(ds, "s")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P19 helper_function_full_fit", clean), body)


# ---------------------------------------------------------------------------
# P20: compound defects on index-split data (two repairable defects)
# ---------------------------------------------------------------------------
_SPLIT_FN = """def split(y, seed, test_size=0.3):
    rng = np.random.RandomState(seed + 100)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = max(1, int(round(len(idx) * test_size)))
        te.extend(idx[:n_te])
        tr.extend(idx[n_te:])
    return np.array(tr), np.array(te)

tr, te = split(y, SEED)"""


def r_compound_scaler_selector_full(ds, clean):
    imp = (
        "from sklearn.feature_selection import SelectKBest, f_classif",
        "from sklearn.preprocessing import StandardScaler",
    )
    k = _k(ds)
    if clean:
        fit_block = (
            "scaler = StandardScaler().fit(X[tr])\n"
            "X_scaled = scaler.transform(X)\n"
            f"selector = SelectKBest(f_classif, k={k}).fit(X[tr], y[tr])"
        )
    else:
        fit_block = (
            "scaler = StandardScaler().fit(X)\n"
            "X_scaled = scaler.transform(X)\n"
            f"selector = SelectKBest(f_classif, k={k}).fit(X, y)"
        )
    body = f"""
{_SPLIT_FN}

{fit_block}
X_train_s = selector.transform(X_scaled[tr])
X_test_s = selector.transform(X_scaled[te])

{_tail(ds, "X_train_s", "X_test_s", y_fit="y[tr]", y_true="y[te]")}
"""
    return _assemble(ds, COMMON_IMPORTS + imp, _doc("P20 compound_scaler_selector_full", clean), body)


RENDERERS: dict[str, Callable[[Dataset, bool], str]] = {
    "scaler_full_fit": r_scaler_full_fit,
    "minmax_full_fit": r_minmax_full_fit,
    "scaler_fit_transform_pre_split": r_scaler_fit_transform_pre_split,
    "robust_full_fit": r_robust_full_fit,
    "imputer_full_fit": r_imputer_full_fit,
    "imputer_fit_transform_pre_split": r_imputer_fit_transform_pre_split,
    "selectk_full_fit": r_selectk_full_fit,
    "variance_threshold_full_fit": r_variance_threshold_full_fit,
    "select_from_model_full_fit": r_select_from_model_full_fit,
    "onehot_full_fit": r_onehot_full_fit,
    "target_encoder_full_fit": r_target_encoder_full_fit,
    "knn_imputer_full_fit": r_knn_imputer_full_fit,
    "peeking_model_fit_on_full": r_peeking_model_fit_on_full,
    "pipeline_fit_full": r_pipeline_fit_full,
    "pipeline_selectk_full": r_pipeline_selectk_full,
    "oversample_before_split": r_oversample_before_split,
    "duplicate_test_rows_into_train": r_duplicate_test_rows_into_train,
    "pca_full_fit": r_pca_full_fit,
    "helper_function_full_fit": r_helper_function_full_fit,
    "compound_scaler_selector_full": r_compound_scaler_selector_full,
}
