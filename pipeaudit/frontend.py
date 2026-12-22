"""Static front end: a light-weight, AST-level dataflow analysis.

The front end parses a script, tracks whether each variable holds the full
data set, a training subset, an evaluation subset, or a combination of rows,
and reports calls to statistics-reading operators whose fitted rows include
evaluation rows.  It also records edit plans (byte offsets) that the repair
module can turn into a minimal patch.

The analysis is deliberately simple and *not* sound: every candidate is meant
to be confirmed by the runtime ledger.  Calls to estimators outside the
semantics registry are reported as ``uncovered`` rather than silently ignored.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Optional

from .semantics import (
    FAMILY_LABELS,
    REGISTRY,
    REPAIRABLE_FAMILIES,
    SEVERITY,
    get_spec,
)

FIT_METHODS = {"fit", "partial_fit", "fit_resample"}
TRANSFORM_METHODS = {"transform", "fit_transform", "inverse_transform"}
PREDICT_METHODS = {"predict", "predict_proba", "predict_log_proba", "decision_function"}

METRIC_FUNCS = {
    "roc_auc_score",
    "accuracy_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "r2_score",
    "mean_squared_error",
    "root_mean_squared_error",
    "mean_absolute_error",
}

COMBINE_FUNCS = {"vstack", "concatenate", "row_stack", "column_stack", "hstack", "stack", "append"}

# origins whose rows are known to contain duplicates of evaluation rows
DUP_ORIGINS = {"concat", "split_dup", "concat_self", "dup_transform"}

DATA_STATES = {"FULL", "TRAIN", "TEST", "MIXED", "DUPLICATED", "UNKNOWN"}
Y_NAMES = {"y", "Y", "target", "targets", "label", "labels", "z", "truth", "y_all", "y_full"}


@dataclass
class Candidate:
    operator: str
    method: str
    family: str
    family_label: str
    severity: str
    file: str
    line: int
    col: int
    end_line: int
    end_col: int
    arg_sources: list
    arg_states: list
    reason: str
    confidence: str = "high"
    repairable: bool = False
    repair_note: str = ""
    edits: list = field(default_factory=list)  # dicts: start,end,replacement,arg_index,before,after

    def to_dict(self) -> dict:
        return {
            "operator": self.operator,
            "method": self.method,
            "family": self.family,
            "family_label": self.family_label,
            "severity": self.severity,
            "line": self.line,
            "end_line": self.end_line,
            "arg_sources": self.arg_sources,
            "arg_states": self.arg_states,
            "reason": self.reason,
            "confidence": self.confidence,
            "repairable": self.repairable,
            "repair_note": self.repair_note,
        }


@dataclass
class ScanResult:
    script: str
    source: str
    candidates: list
    uncovered: list
    evaluation_sites: list
    split_style: Optional[str]
    train_index: Optional[str]
    test_index: Optional[str]
    warnings: list

    def to_dict(self) -> dict:
        return {
            "script": self.script,
            "split_style": self.split_style,
            "candidates": [c.to_dict() for c in self.candidates],
            "uncovered": self.uncovered,
            "evaluation_sites": self.evaluation_sites,
            "warnings": self.warnings,
        }


def _split_func_name(node: ast.AST) -> Optional[str]:
    """Return the name if `node` is a call that looks like a train/test split."""
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    name = None
    if isinstance(fn, ast.Name):
        name = fn.id
    elif isinstance(fn, ast.Attribute):
        name = fn.attr
    if name is None:
        return None
    low = name.lower()
    if name == "train_test_split":
        return name
    if "split" in low and "splitter" not in low and low not in {"rsplit", "splitlines"}:
        return name
    return None


def _ctor_name_from_call(call: ast.Call) -> Optional[str]:
    fn = call.func
    if isinstance(fn, ast.Name) and fn.id in REGISTRY:
        return fn.id
    if isinstance(fn, ast.Attribute) and fn.attr in REGISTRY:
        return fn.attr
    if _call_name(call) in PIPELINE_CTORS:
        return "Pipeline"
    return None


PIPELINE_CTORS = {"make_pipeline", "Pipeline"}


def _call_name(node) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return None


def _pipeline_steps(node: ast.Call) -> list:
    """Return the estimator expressions of a pipeline constructor."""
    if _call_name(node) == "make_pipeline":
        return [a for a in node.args if not isinstance(a, ast.Starred)]
    seq = None
    if node.args:
        seq = node.args[0]
    else:
        for kw in node.keywords:
            if kw.arg == "steps":
                seq = kw.value
                break
    steps = []
    if isinstance(seq, (ast.List, ast.Tuple)):
        for e in seq.elts:
            if isinstance(e, (ast.Tuple, ast.List)) and len(e.elts) == 2:
                steps.append(e.elts[1])
            else:
                steps.append(e)
    return steps


def _pipeline_op_names(node: ast.Call) -> list:
    """Names of the estimator steps of a pipeline constructor, in order."""
    out = []
    for st in _pipeline_steps(node):
        n = _call_name(st) if isinstance(st, ast.Call) else None
        if n:
            out.append(n)
    return out


def _root_names(node) -> set:
    """Names a data expression derives from (subscripts, attributes, calls)."""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        return _root_names(node.value)
    if isinstance(node, ast.Call):
        out = set()
        for a in node.args:
            out |= _root_names(a)
        return out
    if isinstance(node, (ast.List, ast.Tuple)):
        out = set()
        for e in node.elts:
            out |= _root_names(e)
        return out
    return set()


def _is_self_concat(name: str, rhs) -> bool:
    """True for ``X = np.concatenate([X, X[extra]])`` style replication."""
    if not isinstance(rhs, ast.Call):
        return False
    fn = rhs.func
    if not isinstance(fn, ast.Attribute) or fn.attr not in COMBINE_FUNCS:
        return False
    if not rhs.args or not isinstance(rhs.args[0], (ast.List, ast.Tuple)):
        return False
    elts = rhs.args[0].elts
    if len(elts) < 2:
        return False
    roots = set()
    for e in elts:
        roots |= _root_names(e)
    return name in roots


class _Scanner:
    def __init__(self, source: str, path: str):
        self.source = source
        self.path = os.path.abspath(path)
        self.tree = ast.parse(source, filename=path)
        self.states: dict[str, str] = {}
        self.origin: dict[str, str] = {}
        self.classes: dict[str, str] = {}
        self.pipeline_ops: dict[str, list] = {}
        self.split_style: Optional[str] = None
        self.train_index: Optional[str] = None
        self.test_index: Optional[str] = None
        self.array_train_map: dict[str, str] = {}
        self.candidates: list[Candidate] = []
        self.uncovered: list[dict] = []
        self.evaluation_sites: list[dict] = []
        self.warnings: list[str] = []
        self._seen_sites: set = set()
        self._seen_uncov: set = set()
        self._seen_eval: set = set()
        self._line_starts = self._compute_line_starts(source)

    # -- byte offsets --------------------------------------------------------
    @staticmethod
    def _compute_line_starts(source: str) -> list[int]:
        starts = [0]
        off = 0
        for ln in source.splitlines(keepends=True):
            off += len(ln.encode("utf-8"))
            starts.append(off)
        return starts

    def bpos(self, lineno: int, col: int) -> int:
        return self._line_starts[lineno - 1] + col

    # -- top level -----------------------------------------------------------
    def run(self) -> ScanResult:
        self.process_block(self.tree.body)
        # de-duplicate candidates by (operator, line, method, family)
        seen = set()
        uniq = []
        for c in sorted(self.candidates, key=lambda c: (c.line, c.col)):
            k = (c.operator, c.method, c.family, c.line)
            if k in seen:
                continue
            seen.add(k)
            uniq.append(c)
        self.candidates = uniq
        return ScanResult(
            script=self.path,
            source=self.source,
            candidates=self.candidates,
            uncovered=self.uncovered,
            evaluation_sites=self.evaluation_sites,
            split_style=self.split_style,
            train_index=self.train_index,
            test_index=self.test_index,
            warnings=self.warnings,
        )

    def process_block(self, stmts) -> None:
        for st in stmts:
            self.process_stmt(st)

    def process_stmt(self, st) -> None:
        if isinstance(st, ast.FunctionDef) or isinstance(st, ast.AsyncFunctionDef):
            return  # helpers are opaque to the static pass
        if isinstance(st, ast.ClassDef):
            return
        if isinstance(st, ast.Assign):
            res = self.visit_expr(st.value)
            if res is None:
                res = self.eval_state(st.value)
            for tgt in st.targets:
                self.bind(tgt, st.value, res)
            return
        if isinstance(st, ast.AnnAssign):
            if st.value is not None:
                res = self.visit_expr(st.value)
                if res is None:
                    res = self.eval_state(st.value)
                self.bind(st.target, st.value, res)
            return
        if isinstance(st, ast.Expr):
            self.visit_expr(st.value)
            return
        if isinstance(st, (ast.For, ast.AsyncFor)):
            self.visit_expr(st.iter)
            self.bind(st.target, st.iter, "ITER")
            self.process_block(st.body)
            self.process_block(st.orelse)
            return
        if isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                self.visit_expr(item.context_expr)
            self.process_block(st.body)
            return
        if isinstance(st, ast.If):
            self.visit_expr(st.test)
            self.process_block(st.body)
            self.process_block(st.orelse)
            return
        if isinstance(st, (ast.Try,)):
            self.process_block(st.body)
            for h in st.handlers:
                self.process_block(h.body)
            self.process_block(st.orelse)
            self.process_block(st.finalbody)
            return
        if isinstance(st, ast.While):
            self.visit_expr(st.test)
            self.process_block(st.body)
            return

    # -- binding -------------------------------------------------------------
    def bind(self, target, rhs, res) -> None:
        if isinstance(target, ast.Tuple):
            self.bind_tuple(target.elts, rhs, res)
        elif isinstance(target, ast.Name):
            self.bind_single(target.id, rhs, res)
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            # e.g. df["x"] = ... ; visit sub-expressions only
            self.visit_expr(rhs)

    def bind_tuple(self, elts, rhs, res) -> None:
        names = [e.id if isinstance(e, ast.Name) else None for e in elts]
        if any(n is None for n in names):
            return
        # (a) train_test_split(X, y, ...) -> [X_tr, X_te, y_tr, y_te, ...]
        fn_name = _split_func_name(rhs)
        if fn_name == "train_test_split":
            n = len(rhs.args)
            if n >= 1 and len(names) == 2 * n:
                # a split of a data set that was replicated (self-concatenated)
                # can no longer separate training rows from evaluation rows
                dup_source = any(self.eval_state(a) == "DUPLICATED" for a in rhs.args[:n])
                # scikit-learn returns (train_0, test_0, train_1, test_1, ...)
                for i in range(n):
                    tr_name, te_name = names[2 * i], names[2 * i + 1]
                    if dup_source:
                        self.states[tr_name] = "MIXED"
                        self.states[te_name] = "MIXED"
                        self.origin[tr_name] = "split_dup"
                        self.origin[te_name] = "split_dup"
                    else:
                        self.states[tr_name] = "TRAIN"
                        self.origin[tr_name] = "split"
                        self.states[te_name] = "TEST"
                        self.origin[te_name] = "split"
                    arg = rhs.args[i]
                    if isinstance(arg, ast.Name):
                        self.array_train_map[arg.id] = tr_name
                self.split_style = "arrays"
                return
            self.warnings.append(
                f"line {rhs.lineno}: could not map {len(names)} targets to train_test_split with {n} arrays"
            )
            return
        # (b) custom split helper
        if fn_name is not None and len(names) == 2:
            first = rhs.args[0] if rhs.args else None
            first_name = first.id if isinstance(first, ast.Name) else ""
            low = (fn_name + " " + first_name).lower()
            indexy = (
                isinstance(first, ast.Name)
                and (first_name in Y_NAMES or "label" in first_name.lower() or "target" in first_name.lower())
            ) or ("idx" in low or "index" in low)
            if indexy:
                self.states[names[0]] = "IDX_TRAIN"
                self.states[names[1]] = "IDX_TEST"
                self.origin[names[0]] = "split_idx"
                self.origin[names[1]] = "split_idx"
                self.split_style = "index"
                self.train_index = names[0]
                self.test_index = names[1]
            else:
                self.states[names[0]] = "TRAIN"
                self.states[names[1]] = "TEST"
                self.origin[names[0]] = "split"
                self.origin[names[1]] = "split"
                if self.split_style is None:
                    self.split_style = "arrays"
                if isinstance(first, ast.Name):
                    self.array_train_map[first.id] = names[0]
            return
        # (c) tuple literal  (X_tr, X_te) = (X[tr], X[te])
        if isinstance(rhs, (ast.Tuple, ast.List)) and len(rhs.elts) == len(names):
            for e, n in zip(rhs.elts, names):
                st = self.eval_state(e)
                self.states[n] = st if st in DATA_STATES else "UNKNOWN"
                self.origin[n] = "expr"
            return
        # (d) generic data-producing call: e.g. X, y = make_data(SEED)
        if isinstance(rhs, ast.Call) and not isinstance(rhs.func, ast.Attribute):
            for n in names:
                self.states[n] = "FULL"
                self.origin[n] = "data"
            return
        # (e) numpy / dataframe style conversions: keep state of first arg
        if res in DATA_STATES:
            for n in names:
                self.states[n] = res
                self.origin[n] = "expr"
            return
        for n in names:
            self.states.setdefault(n, "UNKNOWN")

    def bind_single(self, name: str, rhs, res) -> None:
        if isinstance(rhs, ast.Call) and _call_name(rhs) in PIPELINE_CTORS:
            self.classes[name] = "Pipeline"
            self.pipeline_ops[name] = _pipeline_op_names(rhs)
            self.states[name] = "ESTIMATOR"
            return
        if res == "ESTIMATOR":
            cls = None
            if isinstance(rhs, ast.Call):
                cls = _ctor_name_from_call(rhs)
                if cls is None and isinstance(rhs.func, ast.Attribute) and rhs.func.attr in FIT_METHODS:
                    cls = self._receiver_class(rhs.func.value)
                if cls is None and isinstance(rhs.func, ast.Name):
                    cls = rhs.func.id
            if cls:
                self.classes[name] = cls
            self.states[name] = "ESTIMATOR"
            return
        if res == "IDX_TRAIN" or res == "IDX_TEST":
            self.states[name] = res
            self.origin[name] = "expr"
            return
        if res in DATA_STATES:
            # replicating the *full* data set (X = concatenate([X, X[extra]]))
            # makes any later split share rows; replicating training rows after
            # a split is legitimate oversampling and stays TRAIN
            if res in ("FULL", "DUPLICATED") and _is_self_concat(name, rhs):
                self.states[name] = "DUPLICATED"
                self.origin[name] = "concat_self"
                return
            self.states[name] = res
            if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute):
                m = rhs.func.attr
                if m in COMBINE_FUNCS:
                    self.origin[name] = "concat"
                elif m in TRANSFORM_METHODS:
                    base_dup = (
                        bool(rhs.args)
                        and isinstance(rhs.args[0], ast.Name)
                        and self.origin.get(rhs.args[0].id) in DUP_ORIGINS
                    )
                    self.origin[name] = "dup_transform" if base_dup else "transform"
                else:
                    self.origin[name] = "call"
            elif isinstance(rhs, ast.Call):
                self.origin[name] = "data" if res == "FULL" else "call"
            elif isinstance(rhs, ast.Subscript):
                self.origin[name] = "slice"
            elif isinstance(rhs, ast.Name):
                self.origin[name] = self.origin.get(rhs.id, "expr")
            else:
                self.origin[name] = "expr"
            return
        # generic constructor of a registered estimator -> remember class name
        if isinstance(rhs, ast.Call):
            cls = _ctor_name_from_call(rhs)
            if cls is not None:
                self.classes[name] = cls
                self.states[name] = "ESTIMATOR"
                return
        if isinstance(rhs, ast.Name) and rhs.id in self.classes:
            self.classes[name] = self.classes[rhs.id]
            self.states[name] = "ESTIMATOR"
            return
        self.states[name] = "UNKNOWN"

    # -- expression evaluation (pure) ---------------------------------------
    def _combine(self, states) -> str:
        states = [s for s in states if s is not None]
        if any(s == "DUPLICATED" for s in states):
            return "DUPLICATED"
        if any(s in ("TEST", "MIXED") for s in states):
            return "MIXED"
        if any(s == "FULL" for s in states):
            return "FULL"
        if states and all(s == "TRAIN" for s in states):
            return "TRAIN"
        return "UNKNOWN"

    def eval_state(self, node) -> str:
        if node is None:
            return "UNKNOWN"
        if isinstance(node, ast.Name):
            return self.states.get(node.id, "UNKNOWN")
        if isinstance(node, ast.Subscript):
            base = self.eval_state(node.value)
            idx = self.eval_state(node.slice)
            if base in ("FULL", "TRAIN", "TEST", "MIXED", "DUPLICATED"):
                if idx == "IDX_TRAIN":
                    return "TRAIN"
                if idx == "IDX_TEST":
                    return "TEST"
                return base
            if base == "UNKNOWN":
                return "UNKNOWN"
            return base if base in DATA_STATES else "UNKNOWN"
        if isinstance(node, (ast.List, ast.Tuple)):
            return self._combine([self.eval_state(e) for e in node.elts])
        if isinstance(node, ast.IfExp):
            return self._combine([self.eval_state(node.body), self.eval_state(node.orelse)])
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id == "train_test_split" or _split_func_name(node) is not None:
                    return "SPLIT"
                if fn.id in METRIC_FUNCS:
                    return "METRIC"
                if fn.id in REGISTRY:
                    return "ESTIMATOR"
                if fn.id in PIPELINE_CTORS:
                    return "ESTIMATOR"
                if fn.id in COMBINE_FUNCS and node.args:
                    return self.eval_state(node.args[0])
                return "FULL"  # data producing helper, e.g. make_data(seed)
            if isinstance(fn, ast.Attribute):
                m = fn.attr
                if m in TRANSFORM_METHODS or m == "fit_transform":
                    if node.args:
                        return self.eval_state(node.args[0])
                    return "UNKNOWN"
                if m in COMBINE_FUNCS:
                    if m in ("hstack", "column_stack", "stack"):
                        return "UNKNOWN"
                    if node.args:
                        return self.eval_state(node.args[0])
                    return "UNKNOWN"
                if m in ("fit", "partial_fit", "fit_resample"):
                    return "ESTIMATOR"
                if m in PREDICT_METHODS:
                    return "PREDICT"
                recv = self.eval_state(fn.value)
                if recv in DATA_STATES:
                    return recv  # row-preserving call on data, e.g. df.dropna()
                return "UNKNOWN"
        if isinstance(node, ast.Attribute):
            recv = self.eval_state(node.value)
            if recv in DATA_STATES:
                return recv  # e.g. bunch.data / bunch.target / arr.T
            return "UNKNOWN"
        return "UNKNOWN"

    # -- expression visiting (records candidates / metrics) -----------------
    def visit_expr(self, node):
        if node is None:
            return
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                m = fn.attr
                if m in FIT_METHODS:
                    self.handle_fit(node, fn.value, m)
                    return
                if m == "fit_transform" or m == "fit_resample":
                    # fit-like AND row-preserving transform
                    if m == "fit_transform":
                        self.handle_fit(node, fn.value, m)
                        for a in node.args:
                            self.visit_expr(a)
                    else:
                        self.handle_fit(node, fn.value, m)
                    return
                if m in COMBINE_FUNCS:
                    self.visit_expr(fn.value)
                    for a in node.args:
                        self.visit_expr(a)
                    for kw in node.keywords:
                        self.visit_expr(kw.value)
                    return
                # generic method call
                self.visit_expr(fn.value)
                for a in node.args:
                    self.visit_expr(a)
                for kw in node.keywords:
                    self.visit_expr(kw.value)
                return
            if isinstance(fn, ast.Name):
                if fn.id in METRIC_FUNCS:
                    self.record_metric(node, fn.id)
                # nested calls inside args
                for a in node.args:
                    self.visit_expr(a)
                for kw in node.keywords:
                    self.visit_expr(kw.value)
                return
            self.visit_expr(fn)
            for a in node.args:
                self.visit_expr(a)
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for e in node.elts:
                self.visit_expr(e)
            return
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                self.visit_expr(k)
                self.visit_expr(v)
            return
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                self.visit_expr(v)
            return
        if isinstance(node, ast.IfExp):
            self.visit_expr(node.test)
            self.visit_expr(node.body)
            self.visit_expr(node.orelse)
            return
        if isinstance(node, ast.Subscript):
            self.visit_expr(node.value)
            self.visit_expr(node.slice)
            return
        if isinstance(node, ast.Attribute):
            self.visit_expr(node.value)
            return
        if isinstance(node, ast.BinOp):
            self.visit_expr(node.left)
            self.visit_expr(node.right)
            return
        if isinstance(node, ast.Compare):
            self.visit_expr(node.left)
            for c in node.comparators:
                self.visit_expr(c)
            return
        if isinstance(node, ast.Lambda):
            return

    def record_metric(self, node, fname: str) -> None:
        key = (node.lineno, fname)
        if key in self._seen_eval:
            return
        self._seen_eval.add(key)
        y_state = self.eval_state(node.args[0]) if node.args else "UNKNOWN"
        self.evaluation_sites.append({"line": node.lineno, "metric_func": fname, "y_true_state": y_state})

    def _receiver_class(self, recv) -> Optional[str]:
        if isinstance(recv, ast.Call):
            n = _call_name(recv)
            if n in PIPELINE_CTORS:
                return "Pipeline"
            return n
        if isinstance(recv, ast.Name):
            return self.classes.get(recv.id)
        return None

    def _note_uncovered(self, operator: str, method: str, line: int) -> None:
        key = (operator, line)
        if key not in self._seen_uncov:
            self._seen_uncov.add(key)
            self.uncovered.append({"operator": operator, "method": method, "line": line})

    def _pipeline_ops_for(self, recv):
        if isinstance(recv, ast.Name):
            return self.pipeline_ops.get(recv.id)
        if isinstance(recv, ast.Call) and _call_name(recv) in PIPELINE_CTORS:
            return _pipeline_op_names(recv)
        return None

    def handle_fit(self, call: ast.Call, recv, method: str) -> None:
        # visit receiver and arguments first (nested calls)
        self.visit_expr(recv)
        for a in call.args:
            self.visit_expr(a)
        for kw in call.keywords:
            self.visit_expr(kw.value)

        cls = self._receiver_class(recv)
        line = call.lineno
        if cls == "Pipeline":
            ops = self._pipeline_ops_for(recv)
            if not ops:
                self._note_uncovered("Pipeline", method, line)
                return
            for opname in ops:
                spec = get_spec(opname)
                if spec is None:
                    self._note_uncovered(opname, method, line)
                    continue
                if spec.family is None:
                    continue
                self._register_fit_site(call, opname, spec, method, via_pipeline=True)
            return
        spec = get_spec(cls) if cls else None
        if cls is None or spec is None:
            self._note_uncovered(cls or "<unknown>", method, line)
            return
        if spec.family is None:
            return  # row-wise, statistics-free operator
        self._register_fit_site(call, cls, spec, method, via_pipeline=False)

    def _register_fit_site(self, call: ast.Call, cls: str, spec, method: str, via_pipeline: bool) -> None:
        line = call.lineno
        # row argument: first positional argument, or keyword X / x / y (LabelEncoder)
        xnode = None
        if call.args:
            xnode = call.args[0]
        else:
            for kw in call.keywords:
                if kw.arg in ("X", "x", "y"):
                    xnode = kw.value
                    break
        if xnode is None:
            return
        xstate = self.eval_state(xnode)
        if xstate not in ("FULL", "TEST", "MIXED", "DUPLICATED"):
            return

        family = spec.family
        family_label = FAMILY_LABELS.get(family, family)
        arg0_name = xnode.id if isinstance(xnode, ast.Name) else None
        dup_derived = bool(arg0_name and self.origin.get(arg0_name) in DUP_ORIGINS)
        if (
            not dup_derived
            and isinstance(xnode, ast.Call)
            and isinstance(xnode.func, ast.Attribute)
            and xnode.func.attr in TRANSFORM_METHODS
            and xnode.args
            and isinstance(xnode.args[0], ast.Name)
        ):
            dup_derived = self.origin.get(xnode.args[0].id) in DUP_ORIGINS
        prefix = f"{cls}.{method} inside a pipeline" if via_pipeline else f"{cls}.{method}"
        mixed_state = xstate in ("MIXED", "DUPLICATED")
        if mixed_state and dup_derived:
            family = "duplicate_rows"
            family_label = FAMILY_LABELS[family]
            reason = (
                f"{prefix} is fitted on rows formed by concatenating training rows "
                "with evaluation rows (duplicate or resampled rows reach model fitting)."
            )
        elif mixed_state:
            reason = f"{prefix} is fitted on a row set that mixes training and evaluation rows."
        elif xstate == "TEST":
            reason = f"{prefix} is fitted directly on evaluation rows."
        else:
            reason = (
                f"{prefix} is fitted on the full data set (training and evaluation rows); "
                "statistics estimated from evaluation rows reach model fitting."
            )

        arg_sources = []
        for a in call.args:
            seg = ast.get_source_segment(self.source, a)
            arg_sources.append(seg if seg is not None else "")
        arg_states = [self.eval_state(a) for a in call.args]

        cand = Candidate(
            operator=cls,
            method=method,
            family=family,
            family_label=family_label,
            severity=SEVERITY.get(family, "medium"),
            file=self.path,
            line=line,
            col=call.col_offset,
            end_line=call.end_lineno or line,
            end_col=call.end_col_offset or call.col_offset,
            arg_sources=arg_sources,
            arg_states=arg_states,
            reason=reason,
        )
        self._plan_edits(call, cand, xstate)
        key = (cls, method, family, line)
        if key not in self._seen_sites:
            self._seen_sites.add(key)
            self.candidates.append(cand)

    # -- repair planning -----------------------------------------------------
    def _train_expr_for(self, argnode, arg_index: int):
        """Return replacement source for a data argument, or None."""
        src = ast.get_source_segment(self.source, argnode)
        if src is None:
            return None
        if isinstance(argnode, ast.Name) and self.split_style == "arrays":
            mapped = self.array_train_map.get(argnode.id)
            if mapped:
                return mapped, mapped
            return None
        if self.split_style == "index" and self.train_index:
            tr = self.train_index
            if isinstance(argnode, (ast.Name, ast.Attribute, ast.Subscript)):
                repl = f"{src}[{tr}]"
            else:
                repl = f"({src})[{tr}]"
            return repl, tr
        return None

    def _plan_edits(self, call: ast.Call, cand: Candidate, xstate: str) -> None:
        if cand.family not in REPAIRABLE_FAMILIES:
            cand.repairable = False
            if cand.family == "duplicate_rows":
                cand.repair_note = (
                    "row set is formed by concatenating training rows with evaluation rows, "
                    "not a plain full-data slice; no automatic rewrite (counterfactual estimate is still available)"
                )
            else:
                cand.repair_note = (
                    "no automatic rewrite for this family (row set is not a plain full-data slice); "
                    "counterfactual estimate is still available"
                )
            return
        if xstate != "FULL":
            cand.repairable = False
            cand.repair_note = f"fit row set is {xstate.lower()}, not the plain full data set"
            return
        needed = []  # (arg_index, argnode)
        for i, a in enumerate(call.args[:2]):
            st = self.eval_state(a)
            if st == "TRAIN":
                continue
            if st in ("FULL", "MIXED", "TEST"):
                needed.append((i, a))
        if not needed:
            return
        edits = []
        for i, a in needed:
            planned = self._train_expr_for(a, i)
            if planned is None:
                cand.repairable = False
                cand.repair_note = (
                    "cannot name a training-row expression for argument "
                    f"'{ast.get_source_segment(self.source, a)}' at line {call.lineno} "
                    "(split variables are not available in a recognised form)"
                )
                return
            repl, _ = planned
            start = self.bpos(a.lineno, a.col_offset)
            end = self.bpos(a.end_lineno, a.end_col_offset)
            before = self.source.encode("utf-8")[start:end].decode("utf-8")
            edits.append(
                {
                    "start": start,
                    "end": end,
                    "replacement": repl,
                    "arg_index": i,
                    "before": before,
                    "after": repl,
                }
            )
        if not edits:
            cand.repairable = False
            cand.repair_note = "nothing to rewrite"
            return
        cand.edits = edits
        cand.repairable = True
        cand.repair_note = "refit the operator on training rows only"


def scan_script(path: str) -> ScanResult:
    """Statically scan a script; does not execute it."""
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    sc = _Scanner(source, path)
    return sc.run()
