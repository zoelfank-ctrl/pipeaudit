"""Command line entry: ``python -m benchmark.leakbench generate|run``."""

from __future__ import annotations

import argparse
import sys


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m benchmark.leakbench",
        description="LeakBench S stratum: generate the controlled cases and score PipeAudit on them.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write leaky/clean scripts and manifest.jsonl")
    g.add_argument("--out", default="benchmark", help="benchmark root: cases/ and manifest.jsonl are written under it (default: benchmark)")
    g.add_argument("--dataset", action="append", default=None, help="restrict to a dataset id (repeatable)")
    g.add_argument("--pattern", action="append", default=None, help="restrict to a pattern name or id (repeatable)")

    r = sub.add_parser("run", help="evaluate PipeAudit on generated cases and write summary JSON/Markdown")
    r.add_argument("--cases", default="benchmark", help="benchmark root written by `generate` (contains manifest.jsonl)")
    r.add_argument("--seeds", default="0-2", help="replay seeds, e.g. '0-2' or '0,2,4' (default: 0-2)")
    r.add_argument("--workers", type=int, default=2, help="worker processes (default: 2)")
    r.add_argument("--limit", type=int, default=0, help="evaluate only the first N cases (smoke test)")
    r.add_argument("--dataset", action="append", default=None, help="restrict to a dataset id (repeatable)")
    r.add_argument("--pattern", action="append", default=None, help="restrict to a pattern name or id (repeatable)")
    r.add_argument("--out", default="benchmark/results/s_layer.json", help="summary JSON path")
    r.add_argument("--md", default="benchmark/results/s_layer_summary.md", help="summary Markdown path")
    r.add_argument("--generate", action="store_true", help="(re)generate the cases before running")
    r.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "generate":
        from .generator import generate

        generate(args.out, datasets=args.dataset, patterns=args.pattern)
        return 0
    from .generator import generate

    if args.generate:
        generate(args.cases, datasets=args.dataset, patterns=args.pattern, quiet=args.quiet)
    from .runner import run_benchmark

    print(
        f"LeakBench run: cases={args.cases} seeds={args.seeds} workers={args.workers}",
        flush=True,
    )
    summary = run_benchmark(
        args.cases,
        seeds=args.seeds,
        workers=args.workers,
        limit=args.limit,
        out_path=args.out,
        md_path=args.md,
        datasets=args.dataset,
        patterns=args.pattern,
        verbose=not args.quiet,
    )
    d = summary["detection"]
    print(
        f"done: {d['case_level']['detected']}/{d['case_level']['cases']} cases detected; "
        f"clean control flagged={d['clean_control']['flagged_cases']}/{d['clean_control']['cases']}; "
        f"wrote {args.out}" + (f" and {args.md}" if args.md else ""),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
