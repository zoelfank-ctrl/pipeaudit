"""Counterfactual engine: turn a defect into a number.

For a leaking operator `o`, the counterfactual pipeline `pi_{-o}` is the same
script in which the rows that belong to the evaluation set are removed from
`o`'s fit call only (they are refitted on training rows only).  The magnitude of
the defect is

    Delta(o) = S(pi) - S(pi_{-o})

where S is the metric the script reports.  With several defects the engine
computes single-defect Delta, sequential contributions in execution order and,
for up to `shapley_max` defects, exact Shapley values over all subsets.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from itertools import combinations
from math import factorial
from typing import Iterable, Optional

import numpy as np

from . import __version__
from .frontend import scan_script
from .ledger import ScriptRunError, run_script, seed_sensitive
from .semantics import (
    FAMILY_LABELS,
    REPAIRABLE_FAMILIES,
    SEVERITY,
    get_spec,
)


def parse_seeds(spec) -> list[int]:
    """Parse '0-9', '0,2,4' or '0-4,9' into a list of ints."""
    if isinstance(spec, (list, tuple)):
        return [int(s) for s in spec]
    if isinstance(spec, int):
        return [spec]
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError("empty seed list")
    return out


def _r(v, nd=6):
    if v is None:
        return None
    try:
        return round(float(v), nd)
    except Exception:
        return v


def summarize(values: Iterable[Optional[float]]) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None, "std": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "count": int(arr.size),
        "mean": _r(arr.mean()),
        "median": _r(np.median(arr)),
        "min": _r(arr.min()),
        "max": _r(arr.max()),
        "std": _r(arr.std(ddof=0)),
    }


def _aggregate_defects(events) -> "OrderedDict[tuple, dict]":
    groups: "OrderedDict[tuple, dict]" = OrderedDict()
    for ev in events:
        if not ev.contaminated:
            continue
        key = ev.op_key
        g = groups.get(key)
        if g is None:
            g = {
                "operator": ev.operator,
                "method": ev.method,
                "file": ev.file,
                "line": int(ev.line),
                "n_rows": int(ev.n_rows),
                "touched": 0,
                "occurrences": 0,
                "hit_mode": ev.hit_mode,
            }
            groups[key] = g
        g["occurrences"] += 1
        if ev.eval_rows_touched > g["touched"]:
            g["touched"] = int(ev.eval_rows_touched)
    return groups


def build_filter_specs(run, fixed_keys) -> dict:
    """Filter specification for a counterfactual run: drop eval rows from fixed ops."""
    acc: dict[tuple, dict] = {}
    for ev in run.events:
        if ev.op_key not in fixed_keys or not ev.contaminated:
            continue
        d = acc.setdefault(ev.op_key, {"mode": ev.hit_mode, "ids": [], "hashes": []})
        if ev.hit_mode == "id" and ev.hit_ids is not None:
            d["ids"].append(np.asarray(ev.hit_ids, dtype=np.int64))
        elif ev.hit_mode == "hash" and ev.hit_hashes is not None:
            d["hashes"].append(np.asarray(ev.hit_hashes, dtype=np.uint64))
    specs = {}
    for key, d in acc.items():
        if d["mode"] == "id" and d["ids"]:
            specs[key] = {"mode": "id", "ids": np.unique(np.concatenate(d["ids"]))}
        elif d["hashes"]:
            specs[key] = {"mode": "hash", "hashes": np.unique(np.concatenate(d["hashes"]))}
    return specs


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, os.getcwd())
    except Exception:
        return path


def _shapley(k: int, v: dict) -> list[float]:
    """Exact Shapley values given v: dict[frozenset]->float (None if undefined)."""
    phi = []
    for i in range(k):
        others = [j for j in range(k) if j != i]
        total = 0.0
        for r in range(len(others) + 1):
            for T in combinations(others, r):
                T = frozenset(T)
                w = factorial(r) * factorial(k - r - 1) / factorial(k)
                total += w * (v[T | {i}] - v[T])
        phi.append(total)
    return phi


def quantify_script(
    script: str,
    metric: str = "auto",
    seeds=(0,),
    attribution: str = "sequential",
    shapley_max: int = 6,
) -> dict:
    """Run baseline + counterfactual replays and return the magnitude report."""
    script = os.path.abspath(script)
    seeds = list(seeds)
    base_runs = [run_script(script, seed=s, metric=metric, strict=False) for s in seeds]
    first = base_runs[0]
    if first.error_kind is not None:
        raise ScriptRunError(first.error_kind, first.error or "baseline run failed")
    metric_name = first.metric_name
    base_values = [r.metric_value for r in base_runs]

    warnings: list[str] = []
    if len(seeds) > 1 and not seed_sensitive(script):
        warnings.append(
            "the script does not read PIPE_AUDIT_SEED; results for different seeds are identical replays"
        )
    base_keys = [tuple(sorted((e.op_key, e.contaminated) for e in r.events)) for r in base_runs]
    if len(set(base_keys)) > 1:
        warnings.append("defect structure differs across seeds; counterfactuals use the first run's defects")

    groups = _aggregate_defects(first.events)
    keys = list(groups.keys())

    # static context (for labels, repair availability and unconfirmed candidates)
    static = scan_script(script)
    static_by_site = {}
    for c in static.candidates:
        static_by_site.setdefault((c.operator, c.line), c)

    # ---- memoised subset metric values -----------------------------------
    cache: dict = {}

    def S(si: int, fixed: frozenset):
        key = (si, fixed)
        if key in cache:
            return cache[key]
        if not fixed:
            val = float(base_values[si])
            cache[key] = val
            return val
        specs = build_filter_specs(base_runs[si], set(fixed))
        if not specs:
            val = float(base_values[si])
            cache[key] = val
            return val
        r = run_script(script, seed=seeds[si], metric=metric_name, filter_ops=specs, strict=False)
        if r.error_kind is not None:
            val = None
        else:
            val = float(r.metric_value) if r.metric_value is not None else None
        cache[key] = val
        return val

    baseline_stats = summarize(base_values)

    # ---- defects ----------------------------------------------------------
    defects = []
    single_deltas: list[list[Optional[float]]] = []
    for i, key in enumerate(keys):
        g = groups[key]
        spec = get_spec(g["operator"])
        cand = static_by_site.get((g["operator"], g["line"]))
        if cand is not None and cand.family in FAMILY_LABELS:
            family = cand.family
        else:
            family = spec.family if spec is not None and spec.family else "unregistered_operator"
        deltas = []
        for si in range(len(seeds)):
            a = S(si, frozenset())
            b = S(si, frozenset({key}))
            deltas.append(None if b is None else a - b)
        single_deltas.append(deltas)
        defects.append(
            {
                "id": f"D{i + 1}",
                "operator": g["operator"],
                "method": g["method"],
                "family": family,
                "family_label": FAMILY_LABELS.get(family, family),
                "severity": SEVERITY.get(family, "medium"),
                "file": _rel(g["file"]),
                "line": g["line"],
                "n_fit_rows": g["n_rows"],
                "n_eval_rows_touched": g["touched"],
                "occurrences": g["occurrences"],
                "hit_mode": g["hit_mode"],
                "confirmed": True,
                "source": "runtime+static" if cand is not None else "runtime_only",
                "auto_repair_available": bool(cand is not None and cand.repairable),
                "counterfactual_delta": summarize(deltas),
                "reason": cand.reason if cand is not None else None,
                "_key": key,
            }
        )

    # ---- all defects fixed -------------------------------------------------
    all_keys = frozenset(keys)
    all_fixed_vals = [S(si, all_keys) for si in range(len(seeds))]
    all_fixed_stats = summarize(all_fixed_vals)
    total_deltas = [
        None if b is None else a - b for a, b in zip(base_values, all_fixed_vals)
    ]
    total_stats = summarize(total_deltas)
    for d in defects:
        d.pop("_key", None)

    # ---- attribution -------------------------------------------------------
    attr_out: dict = {"sequential": None, "shapley": None}
    if keys and attribution in ("sequential", "both"):
        seq = [[None] * len(keys) for _ in seeds]
        for si in range(len(seeds)):
            prev = S(si, frozenset())
            prefix = set()
            for i, key in enumerate(keys):
                prefix.add(key)
                cur = S(si, frozenset(prefix))
                seq[si][i] = None if (cur is None or prev is None) else prev - cur
                prev = cur
        attr_out["sequential"] = [
            {"id": defects[i]["id"], "operator": defects[i]["operator"], "delta": summarize(seq[s][i] for s in range(len(seeds)))}
            for i in range(len(keys))
        ]
    if keys and attribution in ("shapley", "both"):
        k = len(keys)
        if k > shapley_max:
            attr_out["shapley_note"] = f"skipped: {k} defects > shapley_max={shapley_max}"
        else:
            subsets = []
            for r in range(k + 1):
                for comb in combinations(range(k), r):
                    subsets.append(frozenset(keys[j] for j in comb))
            phi_per_seed = []
            for si in range(len(seeds)):
                v = {sub: S(si, sub) for sub in subsets}
                if any(x is None for x in v.values()):
                    continue
                base_s = float(base_values[si])
                # value of fixing subset T = inflation removed by fixing T
                v_idx = {
                    frozenset(j for j in range(k) if keys[j] in sub): base_s - float(val)
                    for sub, val in v.items()
                }
                phi_per_seed.append(_shapley(k, v_idx))
            if phi_per_seed:
                arr = np.asarray(phi_per_seed)
                attr_out["shapley"] = [
                    {"id": defects[i]["id"], "operator": defects[i]["operator"], "value": _r(arr[:, i].mean())}
                    for i in range(k)
                ]
                attr_out["shapley_seeds"] = len(phi_per_seed)
            else:
                attr_out["shapley_note"] = "no seed produced defined values for all subsets"

    # ---- static candidates not confirmed at runtime ------------------------
    defect_sites = {(groups[k]["operator"], groups[k]["line"]) for k in keys}
    unconfirmed = [
        c.to_dict() for c in static.candidates if (c.operator, c.line) not in defect_sites
    ]

    report = {
        "tool": {"name": "PipeAudit", "version": __version__},
        "script": script,
        "metric": metric_name,
        "seeds": seeds,
        "seed_sensitive": seed_sensitive(script),
        "baseline": baseline_stats,
        "defects": defects,
        "clean_all_fixed": all_fixed_stats,
        "inflation_total": total_stats,
        "attribution": attr_out,
        "unconfirmed_static_candidates": unconfirmed,
        "uncovered": static.uncovered,
        "warnings": warnings,
    }
    return report
