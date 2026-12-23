"""Summarise the LeakBench R-stratum prescreen into a JSON digest and a Markdown report.

Reads the artefacts written by the other r_prescreen steps::

    candidates.json   repository-search candidates (raw list after filters)
    repos.jsonl       pinned snapshots (SHA, license, kept .py files)
    scripts.json      statically selected candidate scripts
    run_results.json  per-script audit outcome (PipeAudit worker)
    adjudication.json manual TP / TP-dup / FP / MISS verdicts for flagged scripts

and writes::

    benchmark/results/r_prescreen_summary.json
    benchmark/results/r_prescreen_summary.md

Run ``python -m benchmark.r_prescreen.summarize`` from the PipeAudit root.
"""

from __future__ import annotations

import collections
import datetime as _dt
import json
import os

from pipeaudit import __version__ as TOOL_VERSION

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "benchmark", "results")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _note(text: str, verdict: str) -> str:
    """One-line table note: the first sentence, preferring one that names the
    cause (duplicate rows / in-sample / rolling) when the verdict needs it."""
    import re

    text = (text or "").strip()
    parts = [p.strip() for p in re.split(r"(?<=[.;])\s+", text) if p.strip()]
    if not parts:
        return ""
    if verdict == "TP-dup":
        for p in parts:
            if "duplicat" in p.lower() or "identical" in p.lower() or "coincide" in p.lower():
                return p
    return parts[0]


def build():
    cand = _load(os.path.join(HERE, "candidates.json"))
    repos = [json.loads(l) for l in open(os.path.join(HERE, "repos.jsonl"), encoding="utf-8") if l.strip()]
    sel = _load(os.path.join(HERE, "scripts.json"))
    run = _load(os.path.join(HERE, "run_results.json"))
    adj = _load(os.path.join(HERE, "adjudication.json"))

    recs = run["records"]
    g = lambda r, k: r.get(k) or 0

    # ---- sampling funnel -------------------------------------------------
    by_query = collections.Counter(c.get("query") for c in cand["candidates"])
    frame_queries = [f"Q{i}" for i in range(5, 21)]
    frame_candidates = sum(by_query[q] for q in frame_queries)
    funnel = {
        "queries_total": 20,
        "queries_in_frame": len(frame_queries),
        "candidates_after_filters": int(cand.get("count", len(cand["candidates"]))),
        "candidates_in_frame": int(frame_candidates),
        "snapshots": sum(1 for r in repos if r.get("status") == "ok"),
        "repos_without_license": sum(1 for r in repos if not r.get("license")),
        "scripts_selected": sel["counts"]["selected_scripts"],
        "repos_with_selected_script": sel["counts"]["repos_with_selected_script"],
        "scripts_excluded": sel["counts"]["excluded_scripts"],
        "scripts_excluded_by_reason": sel["counts"]["excluded_by_reason"],
    }

    # ---- run outcomes ----------------------------------------------------
    status_keys = (
        "ok_metric",
        "ok_no_metric",
        "missing_data",
        "missing_dependency",
        "runtime_error",
        "timeout",
    )
    status_counts = collections.Counter(r["status"] for r in recs)
    analysable = [r for r in recs if g(r, "n_fit_events") >= 1 and g(r, "n_eval_calls") >= 1]
    non_analysable = [r for r in recs if not (g(r, "n_fit_events") >= 1 and g(r, "n_eval_calls") >= 1)]
    ana_counts = collections.Counter(r["status"] for r in analysable)
    non_ana_counts = collections.Counter(r["status"] for r in non_analysable)
    all_status_keys = list(status_keys) + [k for k in sorted(status_counts) if k not in status_keys]
    status_counts_analysable = {k: ana_counts.get(k, 0) for k in all_status_keys}
    status_counts_non_analysable = {k: non_ana_counts.get(k, 0) for k in all_status_keys}
    flagged = [r for r in analysable if r.get("defects")]
    clean_analysable = [r for r in analysable if not r.get("defects")]
    quantified_ok_recs = [r for r in flagged if r.get("q_status") == "ok"]
    quantified_with_delta = sum(
        1
        for r in quantified_ok_recs
        if ((r.get("quantification") or {}).get("inflation_total") or {}).get("mean") is not None
    )
    quantified_no_delta = len(quantified_ok_recs) - quantified_with_delta

    adj_by_key = {(a["repo"], a["rel"]): a for a in adj["scripts"]}
    miss_by_key = {(a["repo"], a["rel"]): a for a in adj.get("known_misses", [])}

    rows, missing_verdicts = [], []
    for r in flagged:
        key = (r["repo"], r["rel"])
        a = adj_by_key.get(key)
        if a is None:
            missing_verdicts.append(key)
            verdict = "UNADJUDICATED"
        else:
            verdict = a["verdict"]
        ops = collections.Counter((d["operator"], d["family"], d["line"]) for d in r["defects"])
        touched = sorted({d["eval_rows_touched"] for d in r["defects"]})
        rows.append(
            {
                "repo": r["repo"],
                "script": r["rel"],
                "status": r["status"],
                "defects": len(r["defects"]),
                "operators": [f"{op} L{ln} ({fam})" for (op, fam, ln) in ops],
                "eval_rows_touched": touched,
                "hit_mode": sorted({d["hit_mode"] for d in r["defects"]}),
                "metric": r.get("metric_name"),
                "metric_value": r.get("metric_value"),
                "q_status": r.get("q_status"),
                "verdict": verdict,
                "reason": _note(a["reason"], verdict) if a else "",
            }
        )

    def _agg(verdict):
        sel_rows = [x for x in rows if x["verdict"] == verdict]
        return {
            "scripts": len(sel_rows),
            "repos": len({x["repo"] for x in sel_rows}),
            "defect_instances": sum(x["defects"] for x in sel_rows),
        }

    verdicts = {v: _agg(v) for v in ("TP", "TP-dup", "FP")}
    misses = []
    for (repo, rel), a in miss_by_key.items():
        rr = next((r for r in recs if r["repo"] == repo and r["rel"] == rel), None)
        misses.append(
            {
                "repo": repo,
                "script": rel,
                "status": rr["status"] if rr else None,
                "flagged": False,
                "reason": _note(a["reason"], a.get("verdict", "")),
            }
        )

    fam = collections.Counter(d["family"] for r in flagged for d in r["defects"])
    op_counts = collections.Counter(d["operator"] for r in flagged for d in r["defects"])

    # metric availability among flagged / analysable
    summary = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "tool_version": run.get("tool_version") or run.get("version") or TOOL_VERSION,
        "funnel": funnel,
        "run": {
            "scripts_audited": len(recs),
            "status_counts": {k: status_counts.get(k, 0) for k in all_status_keys},
            "status_counts_analysable": status_counts_analysable,
            "status_counts_non_analysable": status_counts_non_analysable,
            "analysable_scripts": len(analysable),
            "analysable_repos": len({r["repo"] for r in analysable}),
            "clean_analysable_scripts": len(clean_analysable),
            "flagged_scripts": len(flagged),
            "flagged_repos": len({r["repo"] for r in flagged}),
            "flagged_defect_instances": sum(len(r["defects"]) for r in flagged),
            "quantified_ok": len(quantified_ok_recs),
            "quantified_with_delta": quantified_with_delta,
            "quantified_no_delta": quantified_no_delta,
            "quantified_error": sum(1 for r in flagged if r.get("q_status") == "error"),
        },
        "provenance_fixes": {
            "first_pass_flagged_scripts": 22,
            "first_pass_flagged_repos": 15,
            "first_pass_defect_instances": 174,
            "removed_inner_cv_scripts": 3,
            "removed_insample_scripts": 5,
            "after_fixes_flagged_scripts": len(flagged),
            "after_fixes_flagged_repos": len({r["repo"] for r in flagged}),
            "after_fixes_defect_instances": sum(len(r["defects"]) for r in flagged),
        },
        "adjudication": verdicts,
        "flagged": rows,
        "clean_analysable": [
            {
                "repo": r["repo"],
                "script": r["rel"],
                "status": r["status"],
                "metric": r.get("metric_name"),
                "metric_value": r.get("metric_value"),
            }
            for r in clean_analysable
        ],
        "known_misses": misses,
        "defect_family_counts": dict(fam),
        "defect_operator_counts": dict(op_counts),
    }
    if missing_verdicts:
        summary["unadjudicated"] = missing_verdicts

    # ---- markdown --------------------------------------------------------
    L = []
    a = L.append
    a("# LeakBench R stratum - real-repository prescreen (pilot)")
    a("")
    a(f"Generated {summary['generated_at']} by `python -m benchmark.r_prescreen.summarize`.")
    a("")
    a("## 1. Sampling funnel")
    a("")
    a("| stage | n | note |")
    a("|---|---|---|")
    a(f"| GitHub repository-search queries | {funnel['queries_total']} | 4 library-style queries (Q1-Q4) used for exploration only; 16 application-oriented queries (Q5-Q20) form the execution frame |")
    a(f"| candidates after filters | {funnel['candidates_after_filters']} | Python, 30 KB - 4 MB, >= 3 stars, not a fork, not archived; license recorded but not required |")
    a(f"| candidates inside the execution frame | {funnel['candidates_in_frame']} | Q5-Q10: all candidates; Q11-Q20: top 20 by stars per query |")
    a(f"| pinned snapshots (default-branch HEAD SHA) | {funnel['snapshots']} | tarball per SHA; only `.py` (<= 400 KB) and small data files extracted |")
    a(f"| repository candidates without a license file | {funnel['repos_without_license']} | recorded per snapshot, see `repos.jsonl` |")
    a(f"| scripts selected by the static screen | {funnel['scripts_selected']} in {funnel['repos_with_selected_script']} repositories | imports sklearn, calls `.fit` / `.fit_transform`, calls a metric or `.score(`, no network access, all imports available; max 4 scripts per repository |")
    a(f"| scripts excluded by the screen | {funnel['scripts_excluded']} | " + ", ".join(f"{k}: {v}" for k, v in funnel["scripts_excluded_by_reason"].items()) + " |")
    a(f"| scripts audited (one instrumented run each, 45 s timeout) | {summary['run']['scripts_audited']} | seed 0, metric auto; details in `run_results.json` |")
    a("")
    a("## 2. Run outcomes")
    a("")
    a("| status | scripts | meaning |")
    a("|---|---|---|")
    meanings = {
        "ok_metric": "ran to completion, a supported metric was observed",
        "ok_no_metric": "ran to completion, no supported metric call observed",
        "missing_data": "ran until a data file was not found (tried script dir and repository root)",
        "missing_dependency": "failed on an import that is not installed on the audit machine",
        "runtime_error": "failed inside library/user code (API drift, missing column, ...)",
        "timeout": "killed after 45 s (process tree terminated)",
    }
    for k in ("ok_metric", "ok_no_metric", "missing_data", "missing_dependency", "runtime_error", "timeout"):
        a(f"| {k} | {status_counts.get(k, 0)} | {meanings[k]} |")
    a("")
    a(f"- analysable scripts (at least one fit event and one evaluation call): **{summary['run']['analysable_scripts']}** in {summary['run']['analysable_repos']} repositories")
    a(f"- flagged scripts: **{summary['run']['flagged_scripts']}** in {summary['run']['flagged_repos']} repositories ({summary['run']['flagged_defect_instances']} defect instances)")
    a(f"- clean analysable scripts: **{summary['run']['clean_analysable_scripts']}**")
    a(
        f"- counterfactual quantification completed (`q_status == \"ok\"`) for {summary['run']['quantified_ok']} of the "
        f"{summary['run']['flagged_scripts']} flagged scripts: {summary['run']['quantified_with_delta']} returned a "
        f"numeric counterfactual Delta and {summary['run']['quantified_no_delta']} completed with no numeric Delta "
        f"(`inflation_total.mean` is null); {summary['run']['quantified_error']} failed (missing data file, crash after the run, or timeout)"
    )
    a("")
    a("## 3. Manual adjudication of flagged scripts")
    a("")
    a(adj["protocol"])
    a("")
    a("| verdict | scripts | repositories | defect instances |")
    a("|---|---|---|---|")
    for v in ("TP", "TP-dup", "FP"):
        x = verdicts[v]
        a(f"| {v} | {x['scripts']} | {x['repos']} | {x['defect_instances']} |")
    a("")
    a("| repository | script | defects | flagged operator(s) | rows touched | hit | metric | Delta_cf (quantify) | verdict | note |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        q = "ok" if x["q_status"] == "ok" else ("-" if x["q_status"] is None else x["q_status"])
        delta = "-"
        if x["q_status"] == "ok":
            rr = next(r for r in flagged if r["repo"] == x["repo"] and r["rel"] == x["script"])
            d = rr.get("quantification") or {}
            delta = _fmt((d.get("inflation_total") or {}).get("mean"), 6)
        a(
            f"| {x['repo']} | `{x['script']}` | {x['defects']} | " + "; ".join(x["operators"]) + " | "
            + ", ".join(str(t) for t in x["eval_rows_touched"]) + f" | {','.join(x['hit_mode'])} | "
            + f"{x['metric'] or '-'} {_fmt(x['metric_value'], 4)}".strip() + f" | {q} / {delta} | **{x['verdict']}** | {x['reason']} |"
        )
    a("")
    a("### Flagged defect families (instances)")
    a("")
    a("| family | instances |")
    a("|---|---|")
    for k, v in fam.most_common():
        a(f"| {k} | {v} |")
    a("")
    a("### Known misses (no held-out split; outside the contamination criterion)")
    a("")
    for m in misses:
        a(f"- `{m['repo']}` :: `{m['script']}` - {m['reason']}")
    a("")
    a("## 4. Clean analysable scripts")
    a("")
    a("| repository | script | status | metric |")
    a("|---|---|---|---|")
    for c in summary["clean_analysable"]:
        a(f"| {c['repo']} | `{c['script']}` | {c['status']} | {c['metric'] or '-'} {_fmt(c['metric_value'], 4)} |")
    a("")
    a("## 5. Limitations")
    a("")
    for line in LIMITATIONS:
        a(f"- {line}")
    a("")
    return summary, "\n".join(L) + "\n"


LIMITATIONS = [
    "The prescreen is a pilot, not the final R stratum: 16 application-oriented queries, 335 pinned repositories, 98 candidate scripts, 31 analysable scripts. It is not a random sample of public ML code and prevalence must not be extrapolated beyond this frame.",
    "The audit machine had scikit-learn, imbalanced-learn, numpy, pandas, scipy, matplotlib, seaborn, joblib installed; 22 of the 98 scripts were skipped for missing dependencies (torch, xgboost, lightgbm, statsmodels, old sklearn APIs), and 25 hit missing data files (21 of the 25 missing_data scripts were excluded from the analysable set while 4 emitted a fit-and-evaluation pair before failing on a later file).",
    "Each script was run once with seed 0 (`PIPE_AUDIT_SEED=0`); scripts with unseeded randomness give slightly different metric values between runs.",
    "A 45 s wall-clock timeout per script excludes heavy cross-validation labs (1 script in the reported run). Timeouts are load-dependent, so the audited/analysable counts can move by one or two scripts between re-runs on a loaded machine.",
    "Row identity for pandas inputs relies on content hashes. Identical feature rows between the training and the evaluation split (common in coarse tabular data such as house prices or student scores) are reported as overlap although the pipeline code is correct; this is classified as TP-dup, not as code leakage. Content hashes are not comparable across different feature spaces, so a transform applied to a different feature block than the one used by the model is not matched.",
    "The evaluation-row set is the union over the whole run. In rolling-origin / walk-forward workflows (year 2 is the test block of the year-1 model and the training block of the year-2 model) the training rows of a later model legitimately include rows that an earlier model was evaluated on; such scripts are flagged as false positives (2 scripts in this pilot).",
    "In-sample diagnostic predictions (`score(X_train, y_train)` next to a held-out evaluation) are excluded from the evaluation set; scripts that never hold out data (fit and score on exactly the same rows) are therefore not reported as contaminated (2 scripts in this pilot, listed under known misses). They are an evaluation-validity defect rather than test-set leakage.",
    "No per-script ground truth exists before adjudication: every flagged script was read by one adjudicator; the verdicts and reasons are shipped in `adjudication.json` for re-checking.",
]


def main(argv=None) -> int:
    summary, md = build()
    os.makedirs(RESULTS, exist_ok=True)
    jp = os.path.join(RESULTS, "r_prescreen_summary.json")
    mp = os.path.join(RESULTS, "r_prescreen_summary.md")
    with open(jp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print("wrote", jp, "and", mp)
    r = summary["run"]
    print(
        f"funnel: {summary['funnel']['candidates_after_filters']} candidates -> {summary['funnel']['snapshots']} snapshots -> "
        f"{summary['funnel']['scripts_selected']} scripts -> {r['analysable_scripts']} analysable -> {r['flagged_scripts']} flagged"
    )
    print("verdicts:", summary["adjudication"])
    if summary.get("unadjudicated"):
        print("WARNING unadjudicated flagged scripts:", summary["unadjudicated"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
