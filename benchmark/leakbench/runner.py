"""Score PipeAudit against the LeakBench S stratum.

For every case the runner

1. quantifies the leaky script (baseline + per-defect counterfactuals + all-fixed),
2. matches the confirmed defects against the operator-level ground truth,
3. runs the clean control to measure false positives,
4. compares the counterfactual inflation with the clean-script reference
   ``Delta_ref = S(leaky) - S(clean)`` whenever the two are comparable.

The aggregated report is written as JSON and Markdown.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

from pipeaudit import __version__ as TOOL_VERSION
from pipeaudit.counterfactual import parse_seeds, quantify_script
from pipeaudit.frontend import scan_script
from pipeaudit.ledger import run_script

from .generator import load_manifest

EXACT_TOL = 1e-5
NEAR_TOL = 1e-3


def _r(v, nd=6):
    if v is None:
        return None
    try:
        return round(float(v), nd)
    except Exception:
        return None


def _match(expected: list, predicted: list):
    """Multiset match of (operator, family) pairs -> tp, fp, fn."""
    exp = list(expected)
    remaining = list(predicted)
    tp = 0
    for pair in exp:
        if pair in remaining:
            remaining.remove(pair)
            tp += 1
    fp = len(remaining)
    fn = len(exp) - tp
    return tp, fp, fn


def eval_case(task):
    entry, base_dir, seeds = task
    leaky = os.path.join(base_dir, entry["files"]["leaky"])
    clean = os.path.join(base_dir, entry["files"]["clean"])
    exp_pairs = [(e["operator"], e["family"]) for e in entry["expected"]["defects"]]
    static_expected = entry["pattern"]["static_candidates"]
    rec = {
        "case_id": entry["case_id"],
        "pattern": entry["pattern"]["name"],
        "pattern_id": entry["pattern"]["id"],
        "family": entry["pattern"]["family"],
        "macro": entry["pattern"]["macro"],
        "dataset": entry["dataset"]["id"],
        "expected": [{"operator": o, "family": f} for o, f in exp_pairs],
        "predicted": [],
        "tp": 0,
        "fp": 0,
        "fn": len(exp_pairs),
        "detected": False,
        "static_candidates": None,
        "static_expected": static_expected,
        "static_ok": False,
        "uncovered": [],
        "clean": {"contaminated_events": None, "static_candidates": None, "flagged": None, "error": None},
        "metric": entry.get("metric"),
        "comparable": entry["pattern"]["magnitude_reference"] == "clean_script",
        "baseline_mean": None,
        "clean_ref_mean": None,
        "cf_clean_all_fixed_mean": None,
        "delta_ref": None,
        "delta_cf": None,
        "abs_error": None,
        "warnings": [],
        "error": None,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            st = scan_script(leaky)
            rec["static_candidates"] = len(st.candidates)
            rec["static_ok"] = len(st.candidates) == static_expected
            rec["uncovered"] = sorted({u["operator"] for u in st.uncovered})
        except Exception as e:  # pragma: no cover - defensive
            rec["error"] = f"static: {type(e).__name__}: {e}"
            return rec

        try:
            q = quantify_script(leaky, metric="auto", seeds=seeds, attribution="none")
        except Exception as e:
            rec["error"] = f"quantify: {type(e).__name__}: {e}"
            return rec

        rec["metric"] = q["metric"]
        rec["warnings"] = list(q.get("warnings") or [])
        predicted = [
            {
                "operator": d["operator"],
                "family": d["family"],
                "line": d["line"],
                "n_fit_rows": d["n_fit_rows"],
                "eval_rows_touched": d["n_eval_rows_touched"],
                "delta": d["counterfactual_delta"]["mean"],
                "auto_repair": d["auto_repair_available"],
                "source": d["source"],
            }
            for d in q["defects"]
        ]
        rec["predicted"] = predicted
        tp, fp, fn = _match(
            exp_pairs, [(p["operator"], p["family"]) for p in predicted]
        )
        rec.update(tp=tp, fp=fp, fn=fn, detected=(fn == 0))
        rec["baseline_mean"] = q["baseline"]["mean"]
        rec["cf_clean_all_fixed_mean"] = q["clean_all_fixed"]["mean"]
        rec["delta_cf"] = q["inflation_total"]["mean"]

        # ---- clean control -------------------------------------------------
        clean_vals = []
        clean_error = None
        first_bad = None
        try:
            clean_static = len(scan_script(clean).candidates)
        except Exception as e:  # pragma: no cover - defensive
            clean_static = None
            clean_error = f"static: {type(e).__name__}: {e}"
        for s in seeds:
            r = run_script(clean, seed=s, metric=q["metric"], strict=False)
            if r.error_kind is not None:
                clean_error = f"{r.error_kind}: {r.error}"
                break
            clean_vals.append(r.metric_value)
            if first_bad is None:
                first_bad = sum(1 for e in r.events if e.contaminated)
        rec["clean"] = {
            "contaminated_events": first_bad,
            "static_candidates": clean_static,
            "flagged": bool((first_bad or 0) > 0 or (clean_static or 0) > 0),
            "error": clean_error,
        }
        if clean_vals and len(clean_vals) == len(seeds):
            rec["clean_ref_mean"] = _r(statistics.fmean(clean_vals))
            if rec["baseline_mean"] is not None:
                rec["delta_ref"] = _r(rec["baseline_mean"] - rec["clean_ref_mean"])
            if rec["comparable"] and rec["delta_ref"] is not None and rec["delta_cf"] is not None:
                rec["abs_error"] = _r(abs(rec["delta_cf"] - rec["delta_ref"]))
    return rec


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def _ratio(a, b, nd=4):
    return None if not b else round(a / b, nd)


def _prf(tp, fp, fn):
    p = _ratio(tp, tp + fp)
    r = _ratio(tp, tp + fn)
    f1 = None if not p or not r else round(2 * p * r / (p + r), 4)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def _magnitude_stats(recs):
    comp = [r for r in recs if r.get("comparable") and r["abs_error"] is not None]
    errs = [r["abs_error"] for r in comp]
    refs = [r["delta_ref"] for r in comp if r["delta_ref"] is not None]
    cfs = [r["delta_cf"] for r in comp if r["delta_cf"] is not None]
    if not errs:
        return {"cases": 0}
    return {
        "cases": len(errs),
        "mean_abs_error": _r(statistics.fmean(errs)),
        "median_abs_error": _r(statistics.median(errs)),
        "max_abs_error": _r(max(errs)),
        "exact_rate": _ratio(sum(1 for e in errs if e <= EXACT_TOL), len(errs)),
        "within_1e-3_rate": _ratio(sum(1 for e in errs if e <= NEAR_TOL), len(errs)),
        "mean_delta_ref": _r(statistics.fmean(refs)) if refs else None,
        "mean_delta_cf": _r(statistics.fmean(cfs)) if cfs else None,
        "positive_delta_ref_rate": _ratio(sum(1 for v in refs if v > 0), len(refs)) if refs else None,
        "positive_delta_cf_rate": _ratio(sum(1 for v in cfs if v > 0), len(cfs)) if cfs else None,
    }


def summarize(records: list, meta: dict) -> dict:
    n_cases = len(records)
    errors = [r["case_id"] for r in records if r["error"]]

    # ---- defect-level micro (by expected/predicted family) ----------------
    fam_keys = sorted(
        {e["family"] for r in records for e in r["expected"]}
        | {p["family"] for r in records for p in r["predicted"]}
    )
    by_defect_family = {}
    tp_all = fp_all = fn_all = 0
    for fam in fam_keys:
        tp = fp = fn = 0
        for r in records:
            exp = [(e["operator"], e["family"]) for e in r["expected"] if e["family"] == fam]
            pred_raw = [(p["operator"], p["family"]) for p in r["predicted"] if p["family"] == fam]
            t, f_p, f_n = _match(exp, pred_raw)
            tp += t
            fp += f_p
            fn += f_n
        by_defect_family[fam] = _prf(tp, fp, fn)
        tp_all += tp
        fp_all += fp
        fn_all += fn

    # ---- by pattern family --------------------------------------------------
    by_family = {}
    for fam in sorted({r["family"] for r in records}):
        rs = [r for r in records if r["family"] == fam]
        det = sum(1 for r in rs if r["detected"])
        tp = sum(r["tp"] for r in rs)
        fp = sum(r["fp"] for r in rs)
        fn = sum(r["fn"] for r in rs)
        entry = {
            "cases": len(rs),
            "detected_cases": det,
            "case_recall": _ratio(det, len(rs)),
            **_prf(tp, fp, fn),
            "static_ok_cases": sum(1 for r in rs if r["static_ok"]),
            "clean_flagged_cases": sum(1 for r in rs if r["clean"].get("flagged")),
            "magnitude": _magnitude_stats(rs),
        }
        by_family[fam] = entry

    # ---- clean control -------------------------------------------------------
    clean_flagged = [r["case_id"] for r in records if r["clean"].get("flagged")]
    clean_errors = [r["case_id"] for r in records if r["clean"].get("error")]
    noncomp = [r for r in records if not r["comparable"]]
    comp = [r for r in records if r["comparable"]]

    # ---- lists -----------------------------------------------------------------
    missed = [
        {"case_id": r["case_id"], "missing": [
            f"{o}.{f}" for o, f in [(e["operator"], e["family"]) for e in r["expected"]]
            if (o, f) not in [(p["operator"], p["family"]) for p in r["predicted"]]
        ]}
        for r in records
        if r["fn"] > 0
    ]
    false_pos = [
        {"case_id": r["case_id"], "extra": [
            f"{p['operator']}.{p['family']}" for p in r["predicted"]
            if (p["operator"], p["family"]) not in [(e["operator"], e["family"]) for e in r["expected"]]
        ]}
        for r in records
        if r["fp"] > 0
    ]
    top_mag = sorted(
        [r for r in comp if r["delta_ref"] is not None],
        key=lambda r: abs(r["delta_ref"]),
        reverse=True,
    )[:10]
    top_mag = [
        {
            "case_id": r["case_id"],
            "delta_ref": r["delta_ref"],
            "delta_cf": r["delta_cf"],
            "abs_error": r["abs_error"],
        }
        for r in top_mag
    ]

    return {
        "benchmark": "LeakBench S stratum",
        "tool": {"name": "PipeAudit", "version": TOOL_VERSION},
        "run": meta,
        "cases": n_cases,
        "errors": errors,
        "detection": {
            "defect_level": _prf(tp_all, fp_all, fn_all),
            "case_level": {
                "cases": n_cases,
                "detected": sum(1 for r in records if r["detected"]),
                "case_recall": _ratio(sum(1 for r in records if r["detected"]), n_cases),
            },
            "by_defect_family": by_defect_family,
            "by_family": by_family,
            "static": {
                "expected_candidates_total": sum(r["static_expected"] or 0 for r in records),
                "actual_candidates_total": sum(r["static_candidates"] or 0 for r in records),
                "cases_with_expected_static_match": sum(1 for r in records if r["static_ok"]),
                "cases_with_static_candidates": sum(1 for r in records if (r["static_candidates"] or 0) > 0),
                "uncovered_operators": sorted({u for r in records for u in r["uncovered"]}),
            },
            "clean_control": {
                "cases": n_cases,
                "flagged_cases": len(clean_flagged),
                "false_positive_rate": _ratio(len(clean_flagged), n_cases),
                "errors": clean_errors,
                "flagged_examples": clean_flagged[:15],
            },
            "false_positives": false_pos[:30],
            "missed": missed[:40],
        },
        "magnitude": {
            "exact_tolerance": EXACT_TOL,
            "near_tolerance": NEAR_TOL,
            "comparable_cases": len(comp),
            "not_comparable_cases": [r["case_id"] for r in noncomp],
            "overall": _magnitude_stats(comp),
            "by_family": {fam: v["magnitude"] for fam, v in by_family.items()},
            "largest_inflation": top_mag,
        },
        "per_case": records,
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def run_benchmark(
    cases_dir: str,
    seeds=(0, 1, 2),
    workers: int = 2,
    limit: int = 0,
    out_path: str = None,
    md_path: str = None,
    datasets=None,
    patterns=None,
    verbose: bool = True,
) -> dict:
    cases_dir = os.path.abspath(cases_dir)
    seeds = parse_seeds(seeds) if isinstance(seeds, str) else list(seeds)
    entries = load_manifest(cases_dir)
    if datasets:
        entries = [e for e in entries if e["dataset"]["id"] in set(datasets)]
    if patterns:
        want = set(patterns)
        entries = [
            e for e in entries if e["pattern"]["name"] in want or e["pattern"]["id"] in want
        ]
    if limit:
        entries = entries[: int(limit)]
    tasks = [(e, cases_dir, seeds) for e in entries]
    started = time.time()
    records = []
    if workers and workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for i, rec in enumerate(ex.map(eval_case, tasks, chunksize=4), 1):
                records.append(rec)
                if verbose and (i % 25 == 0 or i == len(tasks)):
                    print(f"  [{i}/{len(tasks)}] cases evaluated", flush=True)
    else:
        for i, task in enumerate(tasks, 1):
            records.append(eval_case(task))
            if verbose and (i % 25 == 0 or i == len(tasks)):
                print(f"  [{i}/{len(tasks)}] cases evaluated", flush=True)
    wall = time.time() - started
    meta = {
        "seeds": seeds,
        "workers": int(workers),
        "cases_requested": len(tasks),
        "wall_seconds": round(wall, 1),
        "python": os.sys.version.split()[0],
    }
    summary = summarize(records, meta)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            f.write("\n")
    if md_path:
        os.makedirs(os.path.dirname(os.path.abspath(md_path)) or ".", exist_ok=True)
        with open(md_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(to_markdown(summary))
    return summary


def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def to_markdown(summary: dict) -> str:
    d = summary["detection"]
    m = summary["magnitude"]
    run = summary["run"]
    lines = [
        "# LeakBench S stratum — results",
        "",
        f"- Tool: PipeAudit v{summary['tool']['version']}",
        f"- Cases: {summary['cases']} (leaky + clean control each), seeds {run['seeds']}, "
        f"wall {run['wall_seconds']} s with {run['workers']} worker(s)",
        f"- Case detection: {d['case_level']['detected']}/{d['case_level']['cases']} "
        f"(recall {_fmt(d['case_level']['case_recall'])})",
        f"- Defect level: P={_fmt(d['defect_level']['precision'])} "
        f"R={_fmt(d['defect_level']['recall'])} F1={_fmt(d['defect_level']['f1'])}",
        f"- Clean control: {d['clean_control']['flagged_cases']} flagged of "
        f"{d['clean_control']['cases']} (FPR {_fmt(d['clean_control']['false_positive_rate'])})",
        f"- Magnitude vs clean-script reference: {m['overall'].get('cases', 0)} comparable cases, "
        f"exact {_fmt(m['overall'].get('exact_rate'))}, within 1e-3 {_fmt(m['overall'].get('within_1e-3_rate'))}, "
        f"mean |err| {_fmt(m['overall'].get('mean_abs_error'), 6)}",
        "",
        "## Detection by pattern family",
        "",
        "| family | cases | detected | case recall | P | R | F1 | static ok | clean flagged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fam, v in d["by_family"].items():
        lines.append(
            f"| {fam} | {v['cases']} | {v['detected_cases']} | {_fmt(v['case_recall'])} | "
            f"{_fmt(v['precision'])} | {_fmt(v['recall'])} | {_fmt(v['f1'])} | "
            f"{v['static_ok_cases']}/{v['cases']} | {v['clean_flagged_cases']} |"
        )
    lines += [
        "",
        "## Magnitude by pattern family (Delta_cf vs Delta_ref = S(leaky) - S(clean))",
        "",
        "| family | comparable | mean Delta_ref | mean Delta_cf | mean abs err | exact | within 1e-3 |",
        "|---|---|---|---|---|---|---|",
    ]
    for fam, v in m["by_family"].items():
        if not v.get("cases"):
            lines.append(f"| {fam} | 0 | - | - | - | - | - |")
            continue
        lines.append(
            f"| {fam} | {v['cases']} | {_fmt(v.get('mean_delta_ref'), 5)} | {_fmt(v.get('mean_delta_cf'), 5)} | "
            f"{_fmt(v.get('mean_abs_error'), 5)} | {_fmt(v.get('exact_rate'))} | {_fmt(v.get('within_1e-3_rate'))} |"
        )
    if m.get("not_comparable_cases"):
        lines += [
            "",
            f"Not comparable with a clean-script reference ({len(m['not_comparable_cases'])} cases, "
            "resampling changes the evaluation rows): "
            + ", ".join(m["not_comparable_cases"][:6])
            + (" ..." if len(m["not_comparable_cases"]) > 6 else ""),
        ]
    if d["missed"]:
        lines += ["", "## Missed cases", ""]
        for x in d["missed"][:15]:
            lines.append(f"- `{x['case_id']}`: missing {', '.join(x['missing'])}")
    if d["false_positives"]:
        lines += ["", "## False positives", ""]
        for x in d["false_positives"][:15]:
            lines.append(f"- `{x['case_id']}`: extra {', '.join(x['extra'])}")
    lines.append("")
    return "\n".join(lines)
