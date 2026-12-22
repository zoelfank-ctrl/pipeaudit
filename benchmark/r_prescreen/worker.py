"""Worker: audit one real-repository script in an isolated subprocess.

Invoked by ``run_repos.py``::

    python -m benchmark.r_prescreen.worker --script P --repo-root R --out O [--quantify]

With ``--quantify`` the script is *replayed* to estimate counterfactual
deltas; without it only the static scan and one instrumented run are performed.
The result is written as JSON to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import warnings


def _defect_records(run) -> list[dict]:
    from pipeaudit import semantics

    out = []
    for ev in run.events:
        if not ev.contaminated:
            continue
        spec = semantics.get_spec(ev.operator)
        fam = spec.family if spec is not None else "unregistered_operator"
        out.append(
            {
                "operator": ev.operator,
                "method": ev.method,
                "line": ev.line,
                "family": fam,
                "severity": semantics.SEVERITY.get(fam, "medium"),
                "n_rows": ev.n_rows,
                "eval_rows_touched": ev.eval_rows_touched,
                "hit_mode": ev.hit_mode,
            }
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantify", action="store_true")
    args = ap.parse_args(argv)

    warnings.filterwarnings("ignore")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["PIPE_AUDIT_SEED"] = "0"
    script = os.path.abspath(args.script)
    root = os.path.abspath(args.repo_root)
    for p in (root, os.path.dirname(script)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from pipeaudit.counterfactual import quantify_script
    from pipeaudit.frontend import scan_script
    from pipeaudit.ledger import run_script

    res: dict = {
        "script": script,
        "cwd": os.getcwd(),
        "mode": "quantify" if args.quantify else "run",
        "scan": None,
        "error": None,
    }
    if args.quantify:
        try:
            q = quantify_script(script, seeds=[0], attribution="none")
            res["quantification"] = {
                "metric": q.get("metric"),
                "baseline": q.get("baseline"),
                "clean_all_fixed": q.get("clean_all_fixed"),
                "inflation_total": q.get("inflation_total"),
                "defects": [
                    {
                        "id": d.get("id"),
                        "operator": d.get("operator"),
                        "line": d.get("line"),
                        "family": d.get("family"),
                        "auto_repair_available": d.get("auto_repair_available"),
                        "counterfactual_delta": d.get("counterfactual_delta"),
                    }
                    for d in q.get("defects", [])
                ],
                "warnings": q.get("warnings"),
            }
        except Exception as e:  # noqa: BLE001
            res["error"] = f"quantify: {type(e).__name__}: {e}"
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)
        return 0

    try:
        sc = scan_script(script)
        res["scan"] = {
            "split_style": sc.split_style,
            "candidates": [
                {
                    "operator": c.operator,
                    "method": c.method,
                    "family": c.family,
                    "line": c.line,
                    "repairable": bool(c.repairable),
                    "reason": c.reason,
                }
                for c in sc.candidates
            ],
            "uncovered": list(sc.uncovered)[:20],
            "warnings": list(sc.warnings)[:10],
        }
    except Exception as e:  # noqa: BLE001
        res["scan"] = {"error": f"{type(e).__name__}: {e}"}

    try:
        run = run_script(script, seed=0, metric="auto", strict=False)
        res["run"] = {
            "error_kind": run.error_kind,
            "error": run.error,
            "metric_name": run.metric_name,
            "metric_value": run.metric_value,
            "stdout_tail": (run.stdout or "")[-400:],
            "n_fit_events": len(run.events),
            "n_eval_calls": len(run.eval_calls),
            "n_insample_calls": len(getattr(run, "insample_calls", []) or []),
            "metric_calls": [
                {"metric": c.get("metric"), "value": c.get("value"), "line": c.get("line")}
                for c in (run.metric_calls or [])
            ][:8],
            "events": [
                {
                    "operator": ev.operator,
                    "method": ev.method,
                    "line": ev.line,
                    "n_rows": ev.n_rows,
                    "contaminated": bool(ev.contaminated),
                    "eval_rows_touched": ev.eval_rows_touched,
                    "hit_mode": ev.hit_mode,
                }
                for ev in run.events
            ],
            "defects": _defect_records(run),
            "notes": run.notes[:10],
        }
    except Exception as e:  # noqa: BLE001
        res["run"] = {"error_kind": "worker_exception", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
