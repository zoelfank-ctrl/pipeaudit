"""Select runnable-looking ML scripts inside the pinned repository snapshots.

A file is a *candidate script* when it (i) imports scikit-learn, (ii) calls a
``fit`` / ``fit_transform`` method, and (iii) either calls a metric from
``sklearn.metrics`` or an estimator's ``.score(...)``.  Test files are skipped
(they are not application pipelines).  Scripts whose imports cannot be resolved
from the interpreter or from the repository itself, and scripts that are marked
as needing the network, are recorded but excluded from the offline run.

At most ``MAX_PER_REPO`` scripts are kept per repository, chosen deterministically
by path depth then path.

Usage::

    python -m benchmark.r_prescreen.select
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
import tempfile
import warnings
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS_PATH = os.path.join(HERE, "repos.jsonl")
OUT_PATH = os.path.join(HERE, "scripts.json")
WORK = os.environ.get("PA_R_PRESCREEN_DIR") or os.path.join(tempfile.gettempdir(), "pa_r_prescreen")
SRC_DIR = os.path.join(WORK, "src")

MAX_PER_REPO = 4
MAX_SOURCE_BYTES = 300_000
METRIC_NAMES = {
    "roc_auc_score",
    "accuracy_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "r2_score",
    "mean_squared_error",
    "root_mean_squared_error",
    "mean_absolute_error",
    "log_loss",
    "balanced_accuracy_score",
    "average_precision_score",
    "explained_variance_score",
    "matthews_corrcoef",
}
STDLIB = set(sys.stdlib_module_names)
FIRST_PARTY_ALLOWED = {"sklearn", "numpy", "pandas", "scipy", "imblearn", "pipeaudit", "joblib"}
NET_MODULES = {"requests", "httpx", "urllib3", "kagglehub", "gdown", "wget", "aiohttp"}
NET_FUNCS = {"urlopen", "urlretrieve", "download", "get_file", "fetch_openml", "fetch_california_housing"}


def _is_test_path(rel: str) -> bool:
    low = rel.lower()
    parts = low.split("/")
    base = parts[-1]
    if base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py":
        return True
    if "tests" in parts or "test" in parts[:-1]:
        return True
    return False


def analyse(path: str) -> dict | None:
    try:
        src = open(path, "r", encoding="utf-8", errors="replace").read()
        if len(src) > MAX_SOURCE_BYTES:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except Exception:
        return None

    imports: set[str] = set()
    modules: set[str] = set()
    has_sklearn = False
    has_fit = False
    has_eval = False
    net = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                top = a.name.split(".")[0]
                imports.add(top)
                modules.add(a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.module:
                top = n.module.split(".")[0]
                imports.add(top)
                modules.add(n.module)
                if top == "sklearn":
                    has_sklearn = True
        elif isinstance(n, ast.Call):
            f = n.func
            attr = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if attr in ("fit", "fit_transform"):
                has_fit = True
            if attr in METRIC_NAMES:
                has_eval = True
            if attr in NET_FUNCS or attr.startswith("fetch_"):
                net = True
            if attr.startswith("read_") or attr in ("load",):
                for a in list(n.args) + [k.value for k in n.keywords]:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.split(":", 1)[0].startswith("http"):
                        net = True
        elif isinstance(n, ast.Attribute) and n.attr == "score":
            has_eval = True
    if "sklearn" in modules or has_sklearn:
        has_sklearn = True
    if imports & NET_MODULES:
        net = True
    if not (has_sklearn and has_fit and has_eval):
        return None
    return {"imports": sorted(imports), "net": net}


def _repo_local(name: str, root: str) -> bool:
    for base in (root, os.path.join(root, "src")):
        if os.path.isfile(os.path.join(base, name + ".py")):
            return True
        if os.path.isdir(os.path.join(base, name)):
            return True
    return False


def missing_imports(imports: list[str], root: str) -> list[str]:
    out = []
    for m in imports:
        if m in STDLIB or m in FIRST_PARTY_ALLOWED:
            continue
        if _repo_local(m, root):
            continue
        try:
            if importlib.util.find_spec(m) is not None:
                continue
        except Exception:
            pass
        out.append(m)
    return out


def main() -> int:
    recs = [json.loads(l) for l in open(REPOS_PATH, encoding="utf-8") if l.strip()]
    scripts: list[dict] = []
    excluded: list[dict] = []
    repos_covered: set[str] = set()
    for r in recs:
        if r.get("status") != "ok":
            continue
        full = r["full_name"]
        slug = full.replace("/", "__")
        root = os.path.join(SRC_DIR, slug)
        per_repo = []
        for rel in sorted(r.get("kept_py", []), key=lambda x: (x.count("/"), x)):
            if _is_test_path(rel):
                continue
            path = os.path.join(root, *rel.split("/"))
            if not os.path.isfile(path):
                continue
            info = analyse(path)
            if info is None:
                continue
            miss = missing_imports(info["imports"], root)
            rec = {
                "repo": full,
                "rel": rel,
                "size_bytes": os.path.getsize(path),
                "imports": info["imports"],
                "missing": miss,
                "net_marked": info["net"],
            }
            if info["net"]:
                excluded.append({**rec, "reason": "network_marked"})
                continue
            if miss:
                excluded.append({**rec, "reason": "missing_dependency", "missing": miss})
                continue
            per_repo.append(rec)
        for rec in per_repo[:MAX_PER_REPO]:
            scripts.append(rec)
            repos_covered.add(full)

    out = {
        "description": "candidate application/teaching scripts selected from pinned repository snapshots",
        "max_per_repo": MAX_PER_REPO,
        "counts": {
            "repos_with_snapshot": sum(1 for r in recs if r.get("status") == "ok"),
            "repos_with_selected_script": len(repos_covered),
            "selected_scripts": len(scripts),
            "excluded_scripts": len(excluded),
            "excluded_by_reason": Counter(x["reason"] for x in excluded),
        },
        "scripts": scripts,
        "excluded": excluded,
    }
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({**out["counts"], "excluded_by_reason": dict(out["counts"]["excluded_by_reason"])}, indent=1))
    print("repos with selected scripts:")
    for full in sorted(repos_covered):
        n = sum(1 for s in scripts if s["repo"] == full)
        print(f"  {full} ({n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
