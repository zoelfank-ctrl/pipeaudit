"""Run the PipeAudit audit over every selected script and summarise runnability.

Each script is executed in its own subprocess (worker.py) with a timeout and a
hard-coded ``MPLBACKEND=Agg``.  If the first attempt fails because a data file
is not found relative to the script, the attempt is repeated with the
repository root as working directory.  Scripts with confirmed defects are then
replayed once more in quantify mode (single seed) to obtain counterfactual
magnitudes.

Usage::

    python -m benchmark.r_prescreen.run_repos [--limit N] [--only SUBSTRING] [--workers 4]

Writes ``benchmark/r_prescreen/run_results.json`` (incrementally, resumable).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS_PATH = os.path.join(HERE, "scripts.json")
RESULTS_PATH = os.path.join(HERE, "run_results.json")
WORK = os.environ.get("PA_R_PRESCREEN_DIR") or os.path.join(tempfile.gettempdir(), "pa_r_prescreen")
SRC_DIR = os.path.join(WORK, "src")
OUT_DIR = os.path.join(WORK, "out")

RUN_TIMEOUT = 45
QUANTIFY_TIMEOUT = 60


def _child_env(repo_root: str, script_dir: str) -> dict:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PIPE_AUDIT_SEED"] = "0"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONWARNINGS"] = "ignore"
    # keep each script single-threaded and stop BLAS/joblib from spawning worker
    # pools that would outlive a timed-out run
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"
    parts = [PKG_ROOT, repo_root, script_dir]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _call_worker(script: str, repo_root: str, cwd: str, out_path: str, quantify: bool = False, timeout: int = RUN_TIMEOUT):
    cmd = [
        sys.executable,
        "-m",
        "benchmark.r_prescreen.worker",
        "--script",
        script,
        "--repo-root",
        repo_root,
        "--out",
        out_path,
    ]
    if quantify:
        cmd.append("--quantify")
    t0 = time.time()
    env = _child_env(repo_root, os.path.dirname(script))
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _, errb = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # kill the whole process tree (a script may have spawned joblib/loky
        # workers that inherit the stderr pipe and would otherwise hang kill())
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=20)
        else:
            p.kill()
        try:
            p.communicate(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        return {"_timeout": True, "_wall": round(time.time() - t0, 2)}
    wall = round(time.time() - t0, 2)
    stderr_tail = (errb or b"").decode("utf-8", "replace")[-400:]
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            data = json.load(f)
        data["_rc"] = p.returncode
        data["_wall"] = wall
        data["_stderr_tail"] = stderr_tail
        return data
    return {"_rc": p.returncode, "_wall": wall, "_stderr_tail": stderr_tail, "error": "worker produced no output"}


def _classify(res: dict, timeout: bool) -> tuple[str, dict]:
    if timeout or res.get("_timeout"):
        return "timeout", {"error": f"no result within the timeout"}
    if "run" not in res:
        return "worker_error", {"error": res.get("error") or res.get("_stderr_tail") or "no worker result"}
    run = res["run"]
    ek = run.get("error_kind")
    err = run.get("error") or ""
    if ek is None:
        status = "ok_metric" if run.get("metric_value") is not None else "ok_no_metric"
    elif ek == "metric_not_found":
        status = "ok_no_metric"
    elif ek == "worker_exception":
        status = "worker_error"
    elif "ModuleNotFoundError" in err or "ImportError" in err:
        status = "missing_dependency"
    elif "FileNotFoundError" in err or "No such file or directory" in err:
        status = "missing_data"
    elif "EOFError" in err:
        status = "needs_input"
    else:
        status = "runtime_error"
    return status, {"error_kind": ek, "error": err[:600]}


def process_script(s: dict, meta: dict) -> dict:
    """Run one selected script (both attempts + optional quantify)."""
    key = f"{s['repo']}::{s['rel']}"
    repo = s["repo"]
    root = os.path.join(SRC_DIR, repo.replace("/", "__"))
    script = os.path.join(root, *s["rel"].split("/"))
    rec = {
        "repo": repo,
        "rel": s["rel"],
        "sha": meta.get("sha"),
        "license": meta.get("license"),
        "stars": meta.get("stars"),
        "attempts": [],
    }
    cwds = [os.path.dirname(script), root]
    final = None
    tag = f"{abs(hash(key)) % 10**12}"
    for cwd in cwds:
        if not cwd or not os.path.isdir(cwd):
            continue
        outp = os.path.join(OUT_DIR, f"w_{tag}_run.json")
        if os.path.exists(outp):
            os.remove(outp)
        res = _call_worker(script, root, cwd, outp, quantify=False, timeout=RUN_TIMEOUT)
        status, info = _classify(res, res.get("_timeout", False))
        rec["attempts"].append(
            {"cwd": os.path.relpath(cwd, root) if cwd != root else ".", "status": status, **info, "wall": res.get("_wall")}
        )
        if status == "missing_data" and cwd != root:
            continue  # retry from the repository root
        final = (status, info, res, cwd)
        break
    if final is None:
        status, info, res, cwd = "missing_data", {"error": "no runnable cwd"}, {}, root
    else:
        status, info, res, cwd = final
    rec["status"] = status
    rec["cwd"] = os.path.relpath(cwd, root) if cwd != root else "."
    rec["error"] = info.get("error")
    rec["error_kind"] = info.get("error_kind")
    rec["scan"] = res.get("scan") or {}
    run = res.get("run") or {}
    rec["metric_name"] = run.get("metric_name")
    rec["metric_value"] = run.get("metric_value")
    rec["n_fit_events"] = run.get("n_fit_events")
    rec["n_eval_calls"] = run.get("n_eval_calls")
    rec["n_insample_calls"] = run.get("n_insample_calls")
    rec["metric_calls"] = run.get("metric_calls")
    rec["events"] = run.get("events") or []
    rec["defects"] = run.get("defects") or []
    rec["run_wall"] = res.get("_wall")
    rec["quantification"] = None
    rec["q_status"] = None
    rec["q_error"] = None
    if rec["defects"]:
        qout = os.path.join(OUT_DIR, f"q_{tag}.json")
        if os.path.exists(qout):
            os.remove(qout)
        qres = _call_worker(script, root, cwd, qout, quantify=True, timeout=QUANTIFY_TIMEOUT)
        if qres.get("_timeout"):
            rec["q_status"] = "timeout"
        elif qres.get("quantification"):
            rec["q_status"] = "ok"
            rec["quantification"] = qres["quantification"]
        else:
            rec["q_status"] = "error"
            rec["q_error"] = qres.get("error")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default=None, help="substring filter on repo name")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(SCRIPTS_PATH, encoding="utf-8") as f:
        sel = json.load(f)
    meta = {}
    for line in open(os.path.join(HERE, "repos.jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            meta[r["full_name"]] = r

    done = {}
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, encoding="utf-8") as f:
                prev = json.load(f)
            done = {f"{r['repo']}::{r['rel']}": r for r in prev.get("records", [])}
        except Exception:
            done = {}

    records = [r for r in done.values()]
    pending = []
    for s in sel["scripts"]:
        key = f"{s['repo']}::{s['rel']}"
        if key in done:
            continue
        if args.only and args.only not in s["repo"]:
            continue
        pending.append(s)
    if args.limit:
        pending = pending[: args.limit]

    lock = threading.Lock()

    def save():
        counts = {}
        for r in records:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        with open(RESULTS_PATH, "w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "counts": counts,
                    "records": records,
                },
                f,
                indent=1,
                ensure_ascii=False,
            )

    if args.workers <= 1:
        for s in pending:
            rec = process_script(s, meta)
            records.append(rec)
            save()
            print(f"[{rec['status']:16s}] {rec['repo']} :: {rec['rel']} defects={len(rec['defects'])}", flush=True)
    else:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_script, s, meta): s for s in pending}
            for fut in cf.as_completed(futs):
                s = futs[fut]
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001
                    rec = {"repo": s["repo"], "rel": s["rel"], "status": "worker_error", "error": f"{type(e).__name__}: {e}", "defects": [], "events": [], "scan": {}}
                with lock:
                    records.append(rec)
                    save()
                print(f"[{rec['status']:16s}] {rec['repo']} :: {rec['rel']} defects={len(rec.get('defects', []))}", flush=True)

    counts = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("status counts:", counts)
    print("records:", len(records), "->", RESULTS_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
