"""Write the LeakBench S stratum (scripts + manifest) to disk.

Layout produced under ``--out``::

    <out>/manifest.jsonl
    <out>/cases/S-P07-breast_cancer/leaky.py
    <out>/cases/S-P07-breast_cancer/clean.py
"""

from __future__ import annotations

import json
import os
from typing import Iterable, Optional

from .catalog import DATASET_BY_ID, DATASETS, MACRO_LABELS, PATTERNS, PATTERN_BY_NAME
from .patterns import RENDERERS

TEST_FRACTION = 0.3
METRIC = "roc_auc"


def select_cases(
    datasets: Optional[Iterable[str]] = None,
    patterns: Optional[Iterable[str]] = None,
) -> list:
    ds = list(DATASETS)
    pt = list(PATTERNS)
    if datasets:
        want = set(datasets)
        unknown = want - {d.id for d in ds}
        if unknown:
            raise ValueError(f"unknown dataset id(s): {sorted(unknown)}")
        ds = [d for d in ds if d.id in want]
    if patterns:
        want_p = set(patterns)
        unknown_p = {w for w in want_p if w not in PATTERN_BY_NAME and w not in {p.id for p in pt}}
        if unknown_p:
            raise ValueError(f"unknown pattern(s): {sorted(unknown_p)}")
        pt = [p for p in pt if p.name in want_p or p.id in want_p]
    return [(p, d) for p in pt for d in ds]


def case_id(pattern, dataset) -> str:
    return f"S-{pattern.id}-{dataset.id}"


def build_entry(pattern, dataset) -> dict:
    cid = case_id(pattern, dataset)
    rel_leaky = f"cases/{cid}/leaky.py"
    rel_clean = f"cases/{cid}/clean.py"
    return {
        "case_id": cid,
        "stratum": "S",
        "pattern": {
            "id": pattern.id,
            "name": pattern.name,
            "family": pattern.family,
            "macro": pattern.macro,
            "macro_label": MACRO_LABELS[pattern.macro],
            "description": pattern.description,
            "static_candidates": pattern.static_candidates,
            "repair": pattern.repair,
            "magnitude_reference": pattern.magnitude_reference,
        },
        "dataset": {
            "id": dataset.id,
            "n": dataset.n,
            "p": dataset.p,
            "n_classes": dataset.n_classes,
            "description": dataset.description,
        },
        "metric": METRIC,
        "test_fraction": TEST_FRACTION,
        "seed_env": "PIPE_AUDIT_SEED",
        "files": {"leaky": rel_leaky, "clean": rel_clean},
        "expected": {
            "defects": [{"operator": op, "family": fam} for op, fam in pattern.expected],
        },
    }


def generate(
    out_dir: str,
    datasets: Optional[Iterable[str]] = None,
    patterns: Optional[Iterable[str]] = None,
    quiet: bool = False,
) -> list:
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    entries = []
    for pattern, dataset in select_cases(datasets, patterns):
        cid = case_id(pattern, dataset)
        cdir = os.path.join(out_dir, "cases", cid)
        os.makedirs(cdir, exist_ok=True)
        render = RENDERERS[pattern.name]
        leaky_src = render(dataset, clean=False)
        clean_src = render(dataset, clean=True)
        with open(os.path.join(cdir, "leaky.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(leaky_src)
        with open(os.path.join(cdir, "clean.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(clean_src)
        entry = build_entry(pattern, dataset)
        with open(os.path.join(cdir, "case.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)
            f.write("\n")
        entries.append(entry)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    with open(manifest, "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    info = {
        "stratum": "S",
        "cases": len(entries),
        "patterns": sorted({e["pattern"]["name"] for e in entries}),
        "datasets": sorted({e["dataset"]["id"] for e in entries}),
        "scripts_per_case": 2,
        "manifest": "manifest.jsonl",
    }
    with open(os.path.join(out_dir, "generation.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    if not quiet:
        print(
            f"LeakBench: generated {len(entries)} cases "
            f"({len(info['patterns'])} patterns x {len(info['datasets'])} datasets) in {out_dir}"
        )
    return entries


def load_manifest(cases_dir: str) -> list:
    path = os.path.join(os.path.abspath(cases_dir), "manifest.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
