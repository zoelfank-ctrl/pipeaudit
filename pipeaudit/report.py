"""Report assembly, JSON serialisation and plain-text rendering."""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from . import __version__
from .counterfactual import _aggregate_defects
from .frontend import scan_script
from .ledger import run_script
from .semantics import FAMILY_LABELS, SEVERITY, SEVERITY_RANK, get_spec


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, os.getcwd())
    except Exception:
        return path


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: str, obj) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_scan_report(
    script: str,
    metric: str = "auto",
    seed: int = 0,
    static_only: bool = False,
) -> dict:
    script = os.path.abspath(script)
    static = scan_script(script)
    report = {
        "tool": {"name": "PipeAudit", "version": __version__},
        "script": script,
        "static": static.to_dict(),
        "runtime": None,
        "summary": {},
    }
    defects = []
    runtime_severity = None
    if not static_only:
        r = run_script(script, seed=seed, metric=metric, strict=False)
        if r.error_kind is not None:
            report["runtime"] = {
                "executed": False,
                "error_kind": r.error_kind,
                "error": r.error,
            }
        else:
            static_by_site = {(c.operator, c.line): c for c in static.candidates}
            groups = _aggregate_defects(r.events)
            for i, (key, g) in enumerate(groups.items()):
                spec = get_spec(g["operator"])
                cand = static_by_site.get((g["operator"], g["line"]))
                if cand is not None and cand.family in FAMILY_LABELS:
                    family = cand.family
                else:
                    family = spec.family if spec is not None and spec.family else "unregistered_operator"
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
                        "reason": cand.reason if cand is not None else None,
                    }
                )
            defect_sites = {(g["operator"], g["line"]) for g in groups.values()}
            unconfirmed = [
                c.to_dict() for c in static.candidates if (c.operator, c.line) not in defect_sites
            ]
            report["runtime"] = {
                "executed": True,
                "seed": seed,
                "metric": r.metric_name,
                "metric_value": None if r.metric_value is None else round(float(r.metric_value), 6),
                "n_evaluated_rows": int(len(r.eval_ids)) if r.eval_ids.size else None,
                "eval_calls": r.eval_calls,
                "fit_events": len(r.events),
                "clean_fit_events": sum(1 for e in r.events if not e.contaminated),
                "defects": defects,
                "unconfirmed_static_candidates": unconfirmed,
            }
            if defects:
                runtime_severity = max(defects, key=lambda d: SEVERITY_RANK.get(d["severity"], 0))["severity"]
    if runtime_severity is not None:
        highest = runtime_severity
    elif static.candidates:
        highest = max((c.severity for c in static.candidates), key=lambda s: SEVERITY_RANK.get(s, 0))
    else:
        highest = None
    report["summary"] = {
        "static_candidates": len(static.candidates),
        "uncovered_operators": len(static.uncovered),
        "confirmed_defects": len(defects),
        "highest_severity": highest,
    }
    return report


def gate_failed(severity: Optional[str], fail_on: str) -> bool:
    if fail_on in (None, "", "none") or severity is None:
        return False
    return SEVERITY_RANK.get(severity, 0) >= SEVERITY_RANK.get(fail_on, 99)


def format_scan_text(report: dict) -> str:
    lines = []
    lines.append(
        f"PipeAudit v{report['tool']['version']} | scan | {_rel(report['script'])}"
    )
    st = report["static"]
    lines.append(
        "Static scan: "
        f"{len(st['candidates'])} candidate(s), {len(st['uncovered'])} uncovered operator(s), "
        f"split style={st['split_style'] or 'not recognised'}"
    )
    rt = report.get("runtime")
    if rt is None:
        lines.append("Runtime: skipped (--static-only)")
        for c in st["candidates"]:
            lines.append(
                f"  [{c['severity']}] {c['operator']}.{c['method']} line {c['line']} "
                f"{c['family']} (static candidate)"
            )
    elif not rt.get("executed", False):
        lines.append(f"Runtime: not executed ({rt.get('error_kind')}: {rt.get('error')})")
    else:
        mv = rt.get("metric_value")
        lines.append(
            f"Runtime (seed={rt['seed']}, metric={rt['metric']}={mv}): "
            f"{len(rt['defects'])} confirmed defect(s), {rt['clean_fit_events']} clean fit event(s)"
        )
        for d in rt["defects"]:
            rep = "repairable" if d["auto_repair_available"] else "no auto-repair"
            lines.append(
                f"  [{d['severity']}] {d['id']} {d['operator']}.{d['method']} line {d['line']} "
                f"{d['family']} | fitted rows={d['n_fit_rows']}, eval rows touched={d['n_eval_rows_touched']} "
                f"({d['source']}, {rep})"
            )
            if d.get("reason"):
                lines.append(f"        {d['reason']}")
        if rt.get("unconfirmed_static_candidates"):
            lines.append("Unconfirmed static candidates (not confirmed at runtime):")
            for c in rt["unconfirmed_static_candidates"]:
                lines.append(
                    f"  [static] {c['operator']}.{c['method']} line {c['line']} {c['family']}: {c['reason']}"
                )
    if st.get("uncovered"):
        items = ", ".join(f"{u['operator']}.{u['method']}@line{u['line']}" for u in st["uncovered"])
        lines.append(f"Uncovered operators (not in semantics registry): {items}")
    for w in st.get("warnings", []):
        lines.append(f"Warning: {w}")
    s = report["summary"]
    lines.append(
        f"Summary: {s['confirmed_defects']} confirmed defect(s), highest severity: {s['highest_severity'] or 'none'}"
    )
    return "\n".join(lines)


def format_quantify_text(report: dict) -> str:
    lines = []
    lines.append(
        f"PipeAudit v{report['tool']['version']} | quantify | {_rel(report['script'])} | "
        f"metric={report['metric']} | seeds={report['seeds'][0]}..{report['seeds'][-1]}"
        if len(report["seeds"]) > 1
        else f"PipeAudit v{report['tool']['version']} | quantify | {_rel(report['script'])} | "
        f"metric={report['metric']} | seed={report['seeds'][0]}"
    )
    b = report["baseline"]
    lines.append(
        f"Baseline {report['metric']}: mean {b['mean']} (median {b['median']}, range {b['min']}..{b['max']}, n={b['count']})"
    )
    defects = report["defects"]
    if not defects:
        lines.append("No confirmed defect: every fit event consumed training rows only.")
        return "\n".join(lines)
    lines.append(f"Confirmed defects ({len(defects)}):")
    for d in defects:
        rep = "repairable" if d["auto_repair_available"] else "no auto-repair"
        lines.append(
            f"  [{d['severity']}] {d['id']} {d['operator']}.{d['method']} {d['file']}:{d['line']} "
            f"{d['family']} | fitted rows={d['n_fit_rows']}, eval rows touched={d['n_eval_rows_touched']} ({rep})"
        )
    lines.append("Counterfactual (refit on training rows only):")
    for d in defects:
        c = d["counterfactual_delta"]
        lines.append(
            f"  {d['id']} {d['operator']}.{d['method']}: delta mean {c['mean']} "
            f"(median {c['median']}, range {c['min']}..{c['max']}, n={c['count']})"
        )
    cl = report["clean_all_fixed"]
    inf = report["inflation_total"]
    lines.append(f"All defects fixed (clean reference): mean {cl['mean']} (n={cl['count']})")
    lines.append(f"Total inflation explained: {inf['mean']} (min {inf['min']}, max {inf['max']})")
    attr = report["attribution"]
    if attr.get("sequential"):
        lines.append("Sequential attribution:")
        for a in attr["sequential"]:
            lines.append(f"  {a['id']} {a['operator']}: mean delta {a['delta']['mean']}")
    if attr.get("shapley"):
        lines.append(f"Shapley attribution (seeds used: {attr.get('shapley_seeds')}):")
        for a in attr["shapley"]:
            lines.append(f"  {a['id']} {a['operator']}: phi {a['value']}")
    elif attr.get("shapley_note"):
        lines.append(f"Shapley: {attr['shapley_note']}")
    if report.get("unconfirmed_static_candidates"):
        lines.append(
            f"Unconfirmed static candidates: {len(report['unconfirmed_static_candidates'])}"
        )
    for w in report.get("warnings", []):
        lines.append(f"Warning: {w}")
    return "\n".join(lines)


def format_repair_text(result: dict) -> str:
    lines = []
    lines.append(f"PipeAudit | repair | {_rel(result['script'])}")
    if not result.get("changed"):
        lines.append("No automatic repair was applied.")
        for s in result.get("skipped", []):
            lines.append(f"  skipped {s['operator']}.{s['method']} line {s['line']} {s['family']}: {s['reason']}")
    else:
        lines.append(f"Patched script written to: {result['out']}")
        for a in result["applied"]:
            edits = ", ".join(f"{e['before']} -> {e['after']}" for e in a["edits"])
            lines.append(f"  line {a['line']} {a['operator']}.{a['method']} ({a['family']}): {edits}")
        for s in result.get("skipped", []):
            lines.append(f"  skipped {s['operator']}.{s['method']} line {s['line']} {s['family']}: {s['reason']}")
        lines.append("")
        lines.append(result["diff"].rstrip("\n"))
        v = result.get("verification", {})
        if v.get("ran"):
            lines.append("")
            lines.append(
                f"Verification: baseline {v['baseline_mean']} -> repaired {v['repaired_mean']} "
                f"(counterfactual clean {v['clean_counterfactual_mean']}, residual {v['residual_delta']}, "
                f"contaminated events after={v['contaminated_events_after']}) -> "
                f"{'VERIFIED' if v.get('verified') else 'NOT VERIFIED'}"
            )
            for e in v.get("errors", []):
                lines.append(f"  error: {e}")
    return "\n".join(lines)


def format_scan_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# PipeAudit scan report",
        "",
        f"- script: `{_rel(report['script'])}`",
        f"- confirmed defects: {s['confirmed_defects']}",
        f"- highest severity: {s['highest_severity'] or 'none'}",
        f"- static candidates: {s['static_candidates']}, uncovered operators: {s['uncovered_operators']}",
        "",
    ]
    rt = report.get("runtime") or {}
    if rt.get("executed"):
        lines += [
            f"- baseline {rt['metric']}: {rt['metric_value']} (seed {rt['seed']})",
            "",
            "| id | severity | operator | line | family | fitted rows | eval rows touched | repair |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for d in rt["defects"]:
            lines.append(
                f"| {d['id']} | {d['severity']} | {d['operator']}.{d['method']} | {d['line']} | {d['family']} | "
                f"{d['n_fit_rows']} | {d['n_eval_rows_touched']} | {'auto' if d['auto_repair_available'] else 'manual'} |"
            )
        lines.append("")
    return "\n".join(lines)
