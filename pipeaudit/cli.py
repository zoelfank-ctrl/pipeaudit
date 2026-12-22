"""Command-line interface: pipeaudit scan | quantify | repair."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .counterfactual import parse_seeds, quantify_script
from .ledger import ScriptRunError
from .repair import repair_script
from .report import (
    build_scan_report,
    format_quantify_text,
    format_repair_text,
    format_scan_text,
    gate_failed,
    write_json,
)
from .semantics import SEVERITY_RANK


def _add_common(p):
    p.add_argument("script", help="path to the Python pipeline script to audit")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeaudit",
        description="Localise, quantify and repair data leakage in machine-learning pipelines.",
    )
    p.add_argument("--version", action="version", version=f"pipeaudit {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("scan", help="static scan + instrumented run; list confirmed leaking operators")
    _add_common(s)
    s.add_argument("--seed", type=int, default=0, help="value of PIPE_AUDIT_SEED for the instrumented run")
    s.add_argument("--metric", default="auto", help="metric key (roc_auc, accuracy, f1, rmse, ...) or auto")
    s.add_argument("--static-only", action="store_true", help="do not execute the script")
    s.add_argument("--json", dest="json_path", help="write the JSON report to this path")
    s.add_argument("--md", dest="md_path", help="write a Markdown summary to this path")
    s.add_argument(
        "--fail-on",
        choices=["none", "low", "medium", "high"],
        default="none",
        help="exit with code 1 when a confirmed defect is at or above this severity (CI gate)",
    )

    q = sub.add_parser("quantify", help="counterfactual magnitude and attribution of each defect")
    _add_common(q)
    q.add_argument("--metric", default="auto", help="metric key (roc_auc, accuracy, f1, rmse, ...) or auto")
    q.add_argument("--seeds", default="0", help="seeds for replay, e.g. '0-9' or '0,2,4'")
    q.add_argument(
        "--attribution",
        choices=["sequential", "shapley", "both", "none"],
        default="sequential",
        help="multi-defect attribution (shapley is exact and costs 2^k replays per seed)",
    )
    q.add_argument("--shapley-max", type=int, default=6, help="maximum number of defects for Shapley attribution")
    q.add_argument("--json", dest="json_path", help="write the JSON report to this path")
    q.add_argument("--md", dest="md_path", help="write a Markdown summary to this path")
    q.add_argument(
        "--fail-on",
        choices=["none", "low", "medium", "high"],
        default="none",
        help="exit with code 1 when a confirmed defect is at or above this severity",
    )

    r = sub.add_parser("repair", help="emit a minimal executable patch and verify it by replay")
    _add_common(r)
    r.add_argument("--out", default=None, help="path of the patched script (default: <script>_repaired.py)")
    r.add_argument("--metric", default="auto", help="metric key or auto")
    r.add_argument("--seeds", default="0", help="seeds for the verification replay, e.g. '0-3'")
    r.add_argument("--no-verify", action="store_true", help="skip the verification replay")
    r.add_argument("--json", dest="json_path", help="write the JSON result to this path")

    return p


def _cmd_scan(args) -> int:
    report = build_scan_report(
        args.script, metric=args.metric, seed=args.seed, static_only=args.static_only
    )
    print(format_scan_text(report))
    if args.json_path:
        write_json(args.json_path, report)
        print(f"JSON report written to {args.json_path}")
    if args.md_path:
        from .report import format_scan_markdown

        with open(args.md_path, "w", encoding="utf-8") as f:
            f.write(format_scan_markdown(report))
        print(f"Markdown report written to {args.md_path}")
    return 1 if gate_failed(report["summary"].get("highest_severity"), args.fail_on) else 0


def _cmd_quantify(args) -> int:
    seeds = parse_seeds(args.seeds)
    report = quantify_script(
        args.script,
        metric=args.metric,
        seeds=seeds,
        attribution=args.attribution,
        shapley_max=args.shapley_max,
    )
    print(format_quantify_text(report))
    if args.json_path:
        write_json(args.json_path, report)
        print(f"JSON report written to {args.json_path}")
    if args.md_path:
        with open(args.md_path, "w", encoding="utf-8") as f:
            f.write(_quantify_markdown(report))
        print(f"Markdown report written to {args.md_path}")
    sev = None
    if report["defects"]:
        sev = max((d["severity"] for d in report["defects"]), key=lambda s: SEVERITY_RANK.get(s, 0))
    return 1 if gate_failed(sev, args.fail_on) else 0


def _quantify_markdown(report: dict) -> str:
    lines = [
        "# PipeAudit quantification report",
        "",
        f"- script: `{report['script']}`",
        f"- metric: `{report['metric']}`",
        f"- seeds: {report['seeds']}",
        f"- baseline: mean {report['baseline']['mean']} (median {report['baseline']['median']}, "
        f"range {report['baseline']['min']}..{report['baseline']['max']})",
        f"- all defects fixed: mean {report['clean_all_fixed']['mean']}",
        f"- total inflation explained: {report['inflation_total']['mean']}",
        "",
        "| id | severity | operator | line | family | Delta mean | Delta median | range |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in report["defects"]:
        c = d["counterfactual_delta"]
        lines.append(
            f"| {d['id']} | {d['severity']} | {d['operator']}.{d['method']} | {d['line']} | {d['family']} | "
            f"{c['mean']} | {c['median']} | {c['min']}..{c['max']} |"
        )
    attr = report.get("attribution", {})
    if attr.get("sequential"):
        lines += ["", "## Sequential attribution", "", "| id | operator | mean delta |", "|---|---|---|"]
        for a in attr["sequential"]:
            lines.append(f"| {a['id']} | {a['operator']} | {a['delta']['mean']} |")
    if attr.get("shapley"):
        lines += ["", "## Shapley attribution", "", "| id | operator | phi |", "|---|---|---|"]
        for a in attr["shapley"]:
            lines.append(f"| {a['id']} | {a['operator']} | {a['value']} |")
    lines.append("")
    return "\n".join(lines)


def _cmd_repair(args) -> int:
    seeds = parse_seeds(args.seeds)
    result = repair_script(
        args.script,
        out=args.out,
        seeds=seeds,
        verify=not args.no_verify,
        metric=args.metric,
    )
    print(format_repair_text(result))
    if args.json_path:
        write_json(args.json_path, result)
        print(f"JSON result written to {args.json_path}")
    v = result.get("verification", {})
    if result.get("changed") and v.get("ran") and not v.get("verified"):
        return 1
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            return _cmd_scan(args)
        if args.command == "quantify":
            return _cmd_quantify(args)
        if args.command == "repair":
            return _cmd_repair(args)
        parser.print_help()
        return 2
    except ScriptRunError as e:
        print(f"pipeaudit: {e.kind}: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"pipeaudit: file not found: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"pipeaudit: error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
