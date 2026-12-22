"""Minimal executable repair.

For defects whose fitted row set is the plain full data set, the repair is a
local AST-guided rewrite of the fit arguments: the full-data argument is
replaced by its training-row counterpart (e.g. ``fit(X, y)`` ->
``fit(X[tr], y[tr])`` or -> ``fit(X_train, y_train)``).  The patched script is
written out, a unified diff is returned, and (by default) the patched script is
executed again under the ledger to confirm that contamination disappears and
that the reported metric equals the counterfactual clean value.
"""

from __future__ import annotations

import difflib
import os
from typing import Optional

import numpy as np

from .counterfactual import quantify_script
from .frontend import scan_script
from .ledger import run_script


def apply_edits(source: str, edits: list) -> str:
    """Apply byte-offset edits (dicts with start/end/replacement) to source."""
    data = source.encode("utf-8")
    ordered = sorted(edits, key=lambda e: e["start"], reverse=True)
    prev_start = None
    out = data
    for e in ordered:
        start, end = int(e["start"]), int(e["end"])
        if prev_start is not None and end > prev_start:
            raise ValueError("overlapping edits")
        out = out[:start] + e["replacement"].encode("utf-8") + out[end:]
        prev_start = start
    return out.decode("utf-8")


def make_diff(original: str, patched: str, filename: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(True),
            patched.splitlines(True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def repair_script(
    script: str,
    out: Optional[str] = None,
    seeds=(0,),
    verify: bool = True,
    metric: str = "auto",
) -> dict:
    script = os.path.abspath(script)
    seeds = list(seeds)
    scan = scan_script(script)
    source = scan.source
    filename = os.path.basename(script)

    applied = []
    skipped = []
    all_edits = []
    seen_edits = set()

    for c in scan.candidates:
        if c.repairable and c.edits:
            arg_edits = []
            for e in c.edits:
                key = (e["start"], e["end"], e["replacement"])
                if key not in seen_edits:
                    seen_edits.add(key)
                    all_edits.append(e)
                arg_edits.append(
                    {"arg_index": e["arg_index"], "before": e["before"], "after": e["after"]}
                )
            applied.append(
                {
                    "operator": c.operator,
                    "method": c.method,
                    "family": c.family,
                    "line": c.line,
                    "edits": arg_edits,
                }
            )
        else:
            skipped.append(
                {
                    "operator": c.operator,
                    "method": c.method,
                    "family": c.family,
                    "line": c.line,
                    "reason": c.repair_note or "not repairable automatically",
                }
            )

    if out is None:
        stem, ext = os.path.splitext(script)
        out = f"{stem}_repaired{ext or '.py'}"
    out = os.path.abspath(out)

    if not all_edits:
        return {
            "script": script,
            "out": None,
            "applied": [],
            "skipped": skipped,
            "changed": False,
            "diff": "",
            "verification": {"ran": False, "reason": "no automatic repair is available for the detected defects"},
            "message": "no automatic repair was applied",
        }

    patched = apply_edits(source, all_edits)
    diff = make_diff(source, patched, filename)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(patched)

    result = {
        "script": script,
        "out": out,
        "applied": applied,
        "skipped": skipped,
        "changed": True,
        "diff": diff,
        "verification": {"ran": False},
    }

    if verify:
        # counterfactual reference from the original script
        q = quantify_script(script, metric=metric, seeds=seeds, attribution="none")
        clean_mean = q["clean_all_fixed"]["mean"]
        baseline_mean = q["baseline"]["mean"]
        patched_vals = []
        contaminated_after = 0
        contaminated_sites = []
        errors = []
        for s in seeds:
            r = run_script(out, seed=s, metric=q["metric"], strict=False)
            if r.error_kind is not None:
                errors.append(f"seed {s}: {r.error}")
                continue
            contaminated_after += sum(1 for e in r.events if e.contaminated)
            for e in r.events:
                if e.contaminated:
                    contaminated_sites.append(
                        {"operator": e.operator, "line": e.line, "touched": e.eval_rows_touched}
                    )
            if r.metric_value is not None:
                patched_vals.append(r.metric_value)
        repaired_mean = float(np.mean(patched_vals)) if patched_vals else None
        residual = None
        if repaired_mean is not None and clean_mean is not None:
            residual = round(repaired_mean - clean_mean, 6)
        verified = bool(
            not errors
            and contaminated_after == 0
            and residual is not None
            and abs(residual) <= 1e-6
        )
        result["verification"] = {
            "ran": True,
            "seeds": seeds,
            "metric": q["metric"],
            "baseline_mean": baseline_mean,
            "clean_counterfactual_mean": clean_mean,
            "repaired_mean": None if repaired_mean is None else round(repaired_mean, 6),
            "residual_delta": residual,
            "contaminated_events_after": int(contaminated_after),
            "remaining_contaminated_sites": contaminated_sites,
            "errors": errors,
            "verified": verified,
        }
    return result
