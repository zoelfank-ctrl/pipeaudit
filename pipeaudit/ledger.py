"""Runtime taint ledger.

The ledger executes an audited script under light-weight monkey patches and
records, for every fit-like call, the identities of the rows that were actually
consumed.  Row identity is a per-sample id carried by a tiny ndarray subclass
(`TrackedArray`); ids are created when data are produced by a patched loader
and are propagated through `transform` and row-concatenation hooks.  Arrays
that enter the pipeline without tags fall back to content hashes of their rows,
which still catches duplicated rows.

After a run, a fit event is *contaminated* when its row set intersects the rows
on which the model was evaluated (rows passed to predict/score).  The same
machinery implements the counterfactual: given a defect, rows that belong to
the evaluation set are removed from that operator's fit call only.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import io
import os
import runpy
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import semantics

_ACTIVE: Optional["RuntimeLedger"] = None
_HOOKS_INSTALLED = False
_LIB_ROOTS: Optional[tuple] = None
_OWN_ROOT = os.path.dirname(os.path.abspath(__file__))

COUNTERFACTUAL_UNDEFINED = "counterfactual_undefined"
RUNTIME_ERROR = "runtime_error"
METRIC_NOT_FOUND = "metric_not_found"


class ScriptRunError(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class CounterfactualUndefined(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Row identity carrier
# ---------------------------------------------------------------------------
class TrackedArray(np.ndarray):
    """ndarray subclass carrying a per-row identity vector.

    ``_row_ids`` are integer sample ids assigned by the patched loaders.  When a
    transform is applied to untagged data (e.g. a pandas DataFrame), the output
    carries ``_row_hashes`` -- content hashes of the *source* rows -- so that
    the transformed array can still be matched against the raw rows a later fit
    consumes.
    """

    _row_ids = None
    _row_hashes = None

    def __array_finalize__(self, obj):
        self._row_ids = getattr(obj, "_row_ids", None)
        self._row_hashes = getattr(obj, "_row_hashes", None)

    def __getitem__(self, key):
        out = super().__getitem__(key)
        if not isinstance(out, TrackedArray):
            return out
        if isinstance(key, tuple):
            if not key:  # arr[()] is a 0-d view; there is no row axis to track
                return out
            row_key = key[0]
        else:
            row_key = key
        out._row_ids = _slice_row_vector(getattr(self, "_row_ids", None), row_key)
        out._row_hashes = _slice_row_vector(getattr(self, "_row_hashes", None), row_key)
        return out


def _slice_row_vector(vec, row_key):
    if vec is None:
        return None
    try:
        if isinstance(row_key, (int, np.integer)):
            return None
        if isinstance(row_key, slice):
            return vec[row_key]
        k = np.asarray(row_key)
        if k.dtype == bool:
            return vec[k] if k.shape[0] == vec.shape[0] else None
        return vec[k]
    except Exception:
        return None


def _as_tracked(arr, ids):
    if not isinstance(arr, np.ndarray) or arr.ndim == 0:
        return arr
    ids = np.asarray(ids, dtype=np.int64)
    if arr.shape[0] != ids.shape[0]:
        return arr
    out = arr.view(TrackedArray)
    out._row_ids = ids
    out._row_hashes = None
    return out


def _as_hashed(arr, hashes):
    if not isinstance(arr, np.ndarray) or arr.ndim == 0:
        return arr
    hashes = np.asarray(hashes, dtype=np.uint64)
    if arr.shape[0] != hashes.shape[0]:
        return arr
    out = arr.view(TrackedArray)
    out._row_ids = None
    out._row_hashes = hashes
    return out


def _tracked_ids(X):
    if isinstance(X, TrackedArray):
        ids = getattr(X, "_row_ids", None)
        if ids is not None:
            return np.asarray(ids, dtype=np.int64)
    return None


def _row_hashes_of(X):
    """Row hashes attached to X by a transform, or None."""
    hs = getattr(X, "_row_hashes", None)
    if hs is not None:
        try:
            if len(hs) == len(X):
                return np.asarray(hs, dtype=np.uint64)
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Content hashing fallback
# ---------------------------------------------------------------------------
def _row_hashes(X) -> np.ndarray:
    if hasattr(X, "to_numpy") and not isinstance(X, np.ndarray):
        try:
            arr = X.to_numpy()
        except Exception:
            arr = np.asarray(X)
    else:
        arr = np.asarray(X)
    if arr.dtype == object:
        try:
            arr = arr.astype(str)
        except Exception:
            arr = np.asarray([str(r) for r in arr], dtype=object)
            arr = arr.astype(str)
    if arr.ndim == 0:
        return np.zeros(0, dtype=np.uint64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    arr = np.ascontiguousarray(arr)
    n = arr.shape[0]
    out = np.empty(n, dtype=np.uint64)
    if arr.shape[1] == 0:
        h = int.from_bytes(hashlib.blake2b(b"", digest_size=8).digest(), "little")
        out[:] = h
        return out
    flat = arr.reshape(n, -1)
    for i in range(n):
        out[i] = int.from_bytes(hashlib.blake2b(flat[i].tobytes(), digest_size=8).digest(), "little")
    return out


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
@dataclass
class FitEvent:
    operator: str
    method: str
    file: str
    line: int
    n_rows: int
    ids: Optional[np.ndarray]
    hashes: Optional[np.ndarray]
    contaminated: bool = False
    hit_mode: Optional[str] = None
    hit_ids: Optional[np.ndarray] = None
    hit_hashes: Optional[np.ndarray] = None
    eval_rows_touched: int = 0

    @property
    def op_key(self):
        return (self.operator, self.file, int(self.line))


@dataclass
class RunResult:
    script: str
    seed: Optional[int]
    metric_name: Optional[str]
    metric_value: Optional[float]
    events: list
    eval_ids: np.ndarray
    eval_hashes: np.ndarray
    eval_calls: list
    metric_calls: list
    notes: list
    error_kind: Optional[str] = None
    error: Optional[str] = None
    stdout: str = ""
    insample_calls: list = field(default_factory=list)

    # ------------------------------------------------------------------
    def contaminated_events(self):
        return [e for e in self.events if e.contaminated]

    def clean(self) -> bool:
        return not any(e.contaminated for e in self.events)


_METRIC_CANON = {
    "roc_auc_score": "roc_auc",
    "accuracy_score": "accuracy",
    "f1_score": "f1",
    "precision_score": "precision",
    "recall_score": "recall",
    "r2_score": "r2",
    "mean_squared_error": "mse",
    "root_mean_squared_error": "rmse",
    "mean_absolute_error": "mae",
}
_METRIC_PRIORITY = ["roc_auc", "accuracy", "f1", "r2", "rmse", "mse", "mae", "precision", "recall"]


class RuntimeLedger:
    def __init__(self, target_file: str, filter_ops: Optional[dict] = None):
        self.target_file = os.path.abspath(target_file)
        self.filter_ops = dict(filter_ops or {})
        self.events: list[FitEvent] = []
        self.eval_ids: list[np.ndarray] = []
        self.eval_hashes: list[np.ndarray] = []
        self.eval_calls: list[dict] = []
        self.insample_calls: list[dict] = []
        self._fit_depth = 0
        self.metric_calls: list[dict] = []
        self.notes: list[str] = []
        self._pkg_dir = os.path.dirname(os.path.abspath(__file__))

    # -- call site -------------------------------------------------------
    def callsite(self, frame) -> tuple[str, int]:
        f = frame
        while f is not None:
            fn = os.path.abspath(f.f_code.co_filename)
            if fn == self.target_file:
                return self.target_file, int(f.f_lineno)
            f = f.f_back
        f = frame
        while f is not None:
            fn = os.path.abspath(f.f_code.co_filename)
            if not fn.startswith(self._pkg_dir):
                return fn, int(f.f_lineno)
            f = f.f_back
        return self.target_file, 0

    # -- identity --------------------------------------------------------
    def _identity(self, X):
        ids = _tracked_ids(X)
        if ids is not None:
            return ids, None
        propagated = _row_hashes_of(X)
        if propagated is not None:
            return None, propagated
        try:
            return None, _row_hashes(X)
        except Exception:
            return None, None

    # -- fits ------------------------------------------------------------
    def begin_fit(self, operator: str, method: str, frame, X):
        file, line = self.callsite(frame)
        ids, hashes = self._identity(X)
        try:
            n_rows = int(len(X)) if X is not None else 0
        except Exception:
            n_rows = 0
        ev = FitEvent(
            operator=operator,
            method=method,
            file=file,
            line=line,
            n_rows=n_rows,
            ids=ids,
            hashes=hashes,
        )
        self.events.append(ev)
        spec = self.filter_ops.get(ev.op_key)
        if spec is None or X is None:
            return ev, None
        try:
            mask = self._filter_mask(X, ids, hashes, spec)
        except Exception as e:  # pragma: no cover - defensive
            self.notes.append(f"filter failed for {ev.op_key}: {e}")
            return ev, None
        return ev, mask

    def _filter_mask(self, X, ids, hashes, spec):
        if spec.get("mode") == "id":
            if ids is None:
                self.notes.append(f"filter skipped (no row ids): {spec}")
                return None
            keep = ~np.isin(ids, np.asarray(spec["ids"], dtype=np.int64))
        else:
            if hashes is None:
                hashes = _row_hashes(X)
            keep = ~np.isin(hashes, np.asarray(spec["hashes"], dtype=np.uint64))
        return keep

    # -- predictions -----------------------------------------------------
    def _same_rows_as_prior_fit(self, operator: str, ids, hashes) -> bool:
        """True when the predicted rows are exactly the rows of an earlier fit of
        the same operator -- an in-sample (training-set) diagnostic prediction
        such as ``score(X_train, y_train)``, which is not an evaluation set."""
        for ev in self.events:
            if ev.operator != operator:
                continue
            if ids is not None and ev.ids is not None:
                if ids.size == ev.ids.size and np.array_equal(np.sort(ids), np.sort(ev.ids)):
                    return True
            elif hashes is not None and ev.hashes is not None:
                if hashes.size == ev.hashes.size and np.array_equal(
                    np.sort(hashes), np.sort(ev.hashes)
                ):
                    return True
        return False

    def record_predict(self, X, operator: str) -> None:
        ids, hashes = self._identity(X)
        try:
            n = int(len(X))
        except Exception:
            n = 0
        if self._same_rows_as_prior_fit(operator, ids, hashes):
            self.insample_calls.append({"operator": operator, "n_rows": n})
            return
        if ids is not None:
            self.eval_ids.append(ids)
        if hashes is not None:
            self.eval_hashes.append(hashes)
        self.eval_calls.append(
            {"operator": operator, "n_rows": n, "mode": "id" if ids is not None else "hash"}
        )

    # -- finalize --------------------------------------------------------
    def finalize(self) -> None:
        self.final_eval_ids = (
            np.unique(np.concatenate(self.eval_ids)) if self.eval_ids else np.zeros(0, dtype=np.int64)
        )
        self.final_eval_hashes = (
            np.unique(np.concatenate(self.eval_hashes)) if self.eval_hashes else np.zeros(0, dtype=np.uint64)
        )
        for ev in self.events:
            id_hits = np.zeros(0, dtype=np.int64)
            hash_hits = np.zeros(0, dtype=np.uint64)
            if ev.ids is not None and self.final_eval_ids.size:
                id_hits = np.intersect1d(ev.ids, self.final_eval_ids)
            if ev.hashes is not None and self.final_eval_hashes.size:
                hash_hits = np.intersect1d(ev.hashes, self.final_eval_hashes)
            if id_hits.size:
                ev.hit_mode = "id"
                ev.hit_ids = id_hits
                ev.eval_rows_touched = int(id_hits.size)
                ev.contaminated = True
            elif hash_hits.size:
                ev.hit_mode = "hash"
                ev.hit_hashes = hash_hits
                ev.eval_rows_touched = int(hash_hits.size)
                ev.contaminated = True
            else:
                ev.contaminated = False
                ev.eval_rows_touched = 0

    # -- metric ----------------------------------------------------------
    def resolve_metric(self, requested: str = "auto") -> tuple[str, float]:
        caps = self.metric_calls
        if not caps:
            raise ScriptRunError(
                METRIC_NOT_FOUND,
                "no supported metric call was observed; supported functions: "
                + ", ".join(sorted(_METRIC_CANON)),
            )
        names = [c["metric"] for c in caps]
        if requested in (None, "", "auto"):
            for p in _METRIC_PRIORITY:
                if p in names:
                    vals = [c["value"] for c in caps if c["metric"] == p]
                    return p, float(vals[-1])
            return caps[-1]["metric"], float(caps[-1]["value"])
        vals = [c["value"] for c in caps if c["metric"] == requested]
        if not vals:
            raise ScriptRunError(
                METRIC_NOT_FOUND,
                f"metric '{requested}' was not observed; captured: {sorted(set(names))}",
            )
        return requested, float(vals[-1])


# ---------------------------------------------------------------------------
# Wrappers
# ---------------------------------------------------------------------------
def _sklearn_rel(fn: str):
    """Path relative to the sklearn / imblearn package, or None."""
    for name in ("sklearn", "imblearn"):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__file__", None):
            root = os.path.dirname(os.path.abspath(mod.__file__))
            if fn.startswith(root + os.sep):
                return fn[len(root) + 1:].replace("\\", "/")
    return None


_SCORING_PREFIXES = (
    "model_selection/",
    "metrics/_scorer.py",
    "metrics/_classification.py",
    "metrics/_regression.py",
    "utils/_response.py",
)


def _predict_is_internal(frame) -> bool:
    """True when a predict/score call is issued on behalf of library internals:
    the model-selection scorers (``cross_val_score``, ``GridSearchCV`` folds,
    ``learning_curve``) or a per-estimator prediction on a worker thread
    (``joblib`` runs the per-tree predictions of a forest).  The stack is
    walked outward until the first frame of user / repository code is reached;
    if a scoring frame lies on the way the prediction is internal, whereas a
    user-level ``pipeline.predict(X_test)`` only passes through delegation
    code (``pipelines.py``) and is therefore kept.  A stack that ends without
    reaching user code belongs to a library-spawned worker thread and is
    treated as internal.

    Predictions issued *while* a fit is running are filtered separately via
    ``RuntimeLedger._fit_depth``."""
    stdlib = os.path.dirname(os.__file__)
    f = frame
    for _ in range(200):
        if f is None:
            return True
        try:
            raw = f.f_code.co_filename
            if not raw or raw.startswith("<"):
                return False  # <string>, <stdin>, ... : user code
            fn = os.path.abspath(raw)
        except Exception:
            return False
        if fn.startswith(_OWN_ROOT + os.sep):
            f = f.f_back
            continue
        rel = _sklearn_rel(fn)
        if rel is not None:
            if rel.startswith(_SCORING_PREFIXES):
                return True
            f = f.f_back
            continue
        low = fn.replace("\\", "/").lower()
        if "/site-packages/" in low or "/dist-packages/" in low or fn.startswith(stdlib + os.sep):
            f = f.f_back
            continue
        return False  # user / repository code: a genuine evaluation call
    return True


def _apply_mask(X, y, mask):
    if isinstance(X, TrackedArray):
        Xn = X[mask]
    elif hasattr(X, "iloc"):
        Xn = X.iloc[np.flatnonzero(mask)]
    elif isinstance(X, np.ndarray):
        Xn = X[mask]
    else:
        Xn = [r for r, k in zip(X, mask) if k]
    yn = y
    if y is not None:
        try:
            if len(y) == len(mask):
                if isinstance(y, TrackedArray):
                    yn = y[mask]
                elif hasattr(y, "iloc"):
                    yn = y.iloc[np.flatnonzero(mask)]
                elif isinstance(y, np.ndarray):
                    yn = y[mask]
                else:
                    yn = [v for v, k in zip(y, mask) if k]
        except Exception:
            yn = y
    return Xn, yn


def _wrap_fit(orig):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        led = _ACTIVE
        if led is None:
            return orig(self, *args, **kwargs)
        frame = sys._getframe(1)
        X = args[0] if len(args) >= 1 else kwargs.get("X")
        y = args[1] if len(args) >= 2 else kwargs.get("y")
        ev, mask = led.begin_fit(type(self).__name__, "fit", frame, X)
        new_args, new_kwargs = args, kwargs
        if mask is not None and X is not None:
            try:
                n = len(X)
            except Exception:
                n = -1
            if mask.ndim == 1 and mask.shape[0] == n and not mask.all():
                if int(mask.sum()) == 0:
                    raise CounterfactualUndefined(
                        f"no training rows remain after removing evaluation rows for {ev.operator}"
                    )
                Xn, yn = _apply_mask(X, y, mask)
                new_args = list(args)
                new_kwargs = dict(kwargs)
                if len(args) >= 1:
                    new_args[0] = Xn
                elif "X" in kwargs:
                    new_kwargs["X"] = Xn
                if y is not None and len(mask) == n:
                    if len(args) >= 2:
                        new_args[1] = yn
                    elif "y" in kwargs:
                        new_kwargs["y"] = yn
                new_args = tuple(new_args)
        led._fit_depth += 1
        try:
            return orig(self, *new_args, **new_kwargs)
        finally:
            led._fit_depth -= 1

    wrapper.__pa_wrapped__ = True
    return wrapper


def _wrap_transform(orig):
    @functools.wraps(orig)
    def wrapper(self, X, *args, **kwargs):
        out = orig(self, X, *args, **kwargs)
        if not (isinstance(out, np.ndarray) and out.ndim >= 1):
            return out
        ids = _tracked_ids(X)
        if ids is not None:
            try:
                if out.shape[0] == len(ids):
                    out = _as_tracked(out, ids)
            except Exception:
                pass
            return out
        # untagged input (pandas frame, copied array): keep the source-row
        # identity by carrying content hashes of the rows through the transform
        try:
            hs = _row_hashes_of(X)
            if hs is None and out.shape[0] == len(X):
                hs = _row_hashes(X)
            if hs is not None and out.shape[0] == len(hs):
                out = _as_hashed(out, hs)
        except Exception:
            pass
        return out

    wrapper.__pa_wrapped__ = True
    return wrapper


def _wrap_predict(orig):
    @functools.wraps(orig)
    def wrapper(self, X, *args, **kwargs):
        led = _ACTIVE
        if led is not None:
            try:
                if led._fit_depth == 0 and not _predict_is_internal(sys._getframe(1)):
                    led.record_predict(X, type(self).__name__)
            except Exception:
                pass
        return orig(self, X, *args, **kwargs)

    wrapper.__pa_wrapped__ = True
    return wrapper


def _wrap_score(orig):
    @functools.wraps(orig)
    def wrapper(self, X, y, *args, **kwargs):
        led = _ACTIVE
        if led is not None:
            try:
                if led._fit_depth == 0 and not _predict_is_internal(sys._getframe(1)):
                    led.record_predict(X, type(self).__name__)
            except Exception:
                pass
        return orig(self, X, y, *args, **kwargs)

    wrapper.__pa_wrapped__ = True
    return wrapper


def _wrap_metric(fname: str, orig):
    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        val = orig(*args, **kwargs)
        led = _ACTIVE
        if led is not None:
            try:
                led.metric_calls.append(
                    {
                        "metric": _METRIC_CANON[fname],
                        "value": float(val),
                        "func": fname,
                        "line": int(sys._getframe(1).f_lineno),
                    }
                )
            except Exception:
                pass
        return val

    wrapper.__pa_wrapped__ = True
    return wrapper


def _wrap_concat(orig, kind: str):
    @functools.wraps(orig)
    def wrapper(arrays, *args, **kwargs):
        arrs = list(arrays)
        out = orig(arrs, *args, **kwargs)
        try:
            if kind == "concatenate":
                axis = kwargs.get("axis", args[0] if args else 0)
                if axis not in (0, None):
                    return out
            elif kind == "row_stack":
                pass
            ids_ok = arrs and all(_tracked_ids(a) is not None for a in arrs)
            if ids_ok and isinstance(out, np.ndarray) and out.ndim >= 1:
                ids = np.concatenate([_tracked_ids(a) for a in arrs])
                if out.shape[0] == len(ids):
                    out = _as_tracked(out, ids)
            elif isinstance(out, np.ndarray) and out.ndim >= 1:
                hs_all = [_row_hashes_of(a) for a in arrs]
                if arrs and all(h is not None for h in hs_all):
                    hs = np.concatenate(hs_all)
                    if out.shape[0] == len(hs):
                        out = _as_hashed(out, hs)
        except Exception:
            pass
        return out

    wrapper.__pa_wrapped__ = True
    return wrapper


def _wrap_loader(orig):
    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        res = orig(*args, **kwargs)
        try:
            if isinstance(res, tuple) and len(res) == 2 and all(isinstance(r, np.ndarray) for r in res):
                X, y = res
                if X.ndim >= 1 and y.ndim >= 1 and len(X) == len(y):
                    ids = np.arange(len(X), dtype=np.int64)
                    return _as_tracked(np.asarray(X), ids), _as_tracked(np.asarray(y), ids)
            elif hasattr(res, "data") and hasattr(res, "target") and isinstance(getattr(res, "data"), np.ndarray):
                X = np.asarray(res.data)
                y = np.asarray(res.target)
                if X.ndim >= 1:
                    ids = np.arange(len(X), dtype=np.int64)
                    tracked_x = _as_tracked(X, ids)
                    try:
                        res["data"] = tracked_x
                    except Exception:
                        setattr(res, "data", tracked_x)
                    if y.ndim >= 1 and len(y) == len(X):
                        tracked_y = _as_tracked(y, ids)
                        try:
                            res["target"] = tracked_y
                        except Exception:
                            setattr(res, "target", tracked_y)
        except Exception:
            pass
        return res

    wrapper.__pa_wrapped__ = True
    return wrapper


# ---------------------------------------------------------------------------
# Hook installation
# ---------------------------------------------------------------------------
def _safe_import(module: str):
    try:
        return importlib.import_module(module)
    except Exception:
        return None


def _patch_method(cls, name: str, factory) -> None:
    orig = getattr(cls, name, None)
    if orig is None or not callable(orig):
        return
    if getattr(orig, "__pa_wrapped__", False):
        return
    try:
        setattr(cls, name, factory(orig))
    except Exception:
        pass


def install_hooks() -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    # estimators / transformers from the semantics registry
    for module_name, specs in semantics.registry_by_module().items():
        if module_name == "sklearn.impute":
            _safe_import("sklearn.experimental.enable_iterative_imputer")
        mod = _safe_import(module_name)
        if mod is None:
            continue
        for spec in specs:
            try:
                cls = getattr(mod, spec.name, None)
            except ImportError:
                continue
            if cls is None:
                continue
            _patch_method(cls, "fit", _wrap_fit)
            _patch_method(cls, "transform", _wrap_transform)
            for pname in ("predict", "predict_proba", "predict_log_proba", "decision_function"):
                _patch_method(cls, pname, _wrap_predict)
            _patch_method(cls, "score", _wrap_score)

    # metric functions
    mm = _safe_import("sklearn.metrics")
    if mm is not None:
        for fname in list(_METRIC_CANON):
            fn = getattr(mm, fname, None)
            if fn is not None and not getattr(fn, "__pa_wrapped__", False):
                try:
                    setattr(mm, fname, _wrap_metric(fname, fn))
                except Exception:
                    pass

    # dataset loaders (give root arrays their initial row ids)
    ds = _safe_import("sklearn.datasets")
    if ds is not None:
        loader_names = (
            "make_classification",
            "make_regression",
            "make_blobs",
            "make_moons",
            "make_circles",
            "load_breast_cancer",
            "load_wine",
            "load_iris",
            "load_diabetes",
            "load_digits",
            "load_linnerud",
        )
        for fname in loader_names:
            fn = getattr(ds, fname, None)
            if fn is not None and not getattr(fn, "__pa_wrapped__", False):
                try:
                    setattr(ds, fname, _wrap_loader(fn))
                except Exception:
                    pass

    # numpy row-combination functions preserve ids
    for fname in ("vstack", "concatenate", "row_stack"):
        fn = getattr(np, fname, None)
        if fn is not None and not getattr(fn, "__pa_wrapped__", False):
            try:
                setattr(np, fname, _wrap_concat(fn, fname))
            except Exception:
                pass
    _HOOKS_INSTALLED = True


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def run_script(
    path: str,
    seed: Optional[int] = None,
    metric: str = "auto",
    filter_ops: Optional[dict] = None,
    strict: bool = False,
) -> RunResult:
    """Run `path` under instrumentation and return a RunResult.

    With strict=False execution errors are captured in `error_kind`/`error`
    instead of being raised (used by the counterfactual engine).
    """
    install_hooks()
    path = os.path.abspath(path)
    ledger = RuntimeLedger(path, filter_ops=filter_ops)
    old_env = os.environ.get("PIPE_AUDIT_SEED")
    if seed is not None:
        os.environ["PIPE_AUDIT_SEED"] = str(seed)
    buf = io.StringIO()
    global _ACTIVE
    prev = _ACTIVE
    _ACTIVE = ledger
    error_kind = None
    error = None
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(path, run_name="__main__")
    except CounterfactualUndefined as e:
        error_kind = COUNTERFACTUAL_UNDEFINED
        error = str(e)
    except SystemExit as e:
        code = getattr(e, "code", 0)
        if code not in (0, None):
            error_kind = RUNTIME_ERROR
            error = f"script exited with code {code}"
    except Exception as e:
        error_kind = RUNTIME_ERROR
        error = f"{type(e).__name__}: {e}"
    finally:
        _ACTIVE = prev
        if old_env is None:
            os.environ.pop("PIPE_AUDIT_SEED", None)
        else:
            os.environ["PIPE_AUDIT_SEED"] = old_env
    ledger.finalize()

    metric_name = None
    metric_value = None
    if error_kind is None:
        try:
            metric_name, metric_value = ledger.resolve_metric(metric)
        except ScriptRunError as e:
            error_kind, error = e.kind, str(e)
            if strict:
                raise

    res = RunResult(
        script=path,
        seed=seed,
        metric_name=metric_name,
        metric_value=metric_value,
        events=ledger.events,
        eval_ids=ledger.final_eval_ids,
        eval_hashes=ledger.final_eval_hashes,
        eval_calls=ledger.eval_calls,
        metric_calls=ledger.metric_calls,
        notes=ledger.notes,
        error_kind=error_kind,
        error=error,
        stdout=buf.getvalue(),
        insample_calls=list(ledger.insample_calls),
    )
    if strict and error_kind is not None:
        raise ScriptRunError(error_kind, error or "script execution failed")
    return res


def seed_sensitive(script_path: str) -> bool:
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            return "PIPE_AUDIT_SEED" in f.read()
    except Exception:
        return False
