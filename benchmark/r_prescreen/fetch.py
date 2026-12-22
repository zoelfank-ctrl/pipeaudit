"""Download pinned snapshots of the R-prescreen repositories.

For every candidate of the application-oriented queries (Q5-Q10) the default
branch HEAD is resolved to a commit SHA with ``git ls-remote`` and the tarball
``https://codeload.github.com/<owner>/<repo>/tar.gz/<sha>`` is downloaded.  Only
small text/data files needed to run classical ML scripts are extracted (``.py``
sources and data files up to MAX_DATA_BYTES); notebooks and binary assets are
skipped.  The snapshot metadata (SHA, license, stars, kept files) is stored in
``benchmark/r_prescreen/repos.jsonl``; the extracted trees live in a scratch
dir outside the repository.
"""

from __future__ import annotations

import concurrent.futures as cf
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CAND_PATH = os.path.join(HERE, "candidates.json")
REPOS_PATH = os.path.join(HERE, "repos.jsonl")
WORK = os.environ.get("PA_R_PRESCREEN_DIR") or os.path.join(tempfile.gettempdir(), "pa_r_prescreen")
SRC_DIR = os.path.join(WORK, "src")

FRAME_QUERIES = {f"Q{i}" for i in range(5, 21)}
# Queries Q5-Q10 were the first application frame (all candidates fetched);
# Q11-Q20 contribute their 20 highest-starred candidates each so that the
# download stays bounded while covering every application query.
TOP_PER_QUERY = {f"Q{i}": 20 for i in range(11, 21)}
SOURCE_EXTS = {".py"}
DATA_EXTS = {".csv", ".txt", ".tsv", ".json", ".yml", ".yaml", ".names", ".data"}
MAX_DATA_BYTES = 2_000_000
MAX_SOURCE_BYTES = 400_000
UA = "pipeaudit-leakbench-research"


def resolve_sha(full_name: str, branch: str) -> tuple[str | None, str]:
    url = f"https://github.com/{full_name}.git"
    for ref in (f"refs/heads/{branch}", "HEAD"):
        try:
            out = subprocess.run(
                ["git", "ls-remote", url, ref],
                capture_output=True,
                text=True,
                timeout=45,
            ).stdout.strip()
            if out:
                sha = out.split()[0]
                return sha, "ls-remote"
        except Exception:
            pass
    return None, "unresolved"


def download_tarball(full_name: str, sha: str) -> bytes:
    url = f"https://codeload.github.com/{full_name}/tar.gz/{sha}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last = None
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"download failed for {full_name}@{sha}: {last}")


def extract(blob: bytes, dest: str) -> tuple[list[str], list[str]]:
    """Extract small .py and data files from a GitHub tarball; return (kept, skipped_big)."""
    kept, skipped = [], []
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = m.name.split("/", 1)
            if len(parts) != 2:
                continue
            rel = parts[1]
            if rel.startswith(".") or "/." in rel or "__pycache__" in rel:
                continue
            ext = os.path.splitext(rel)[1].lower()
            if ext in SOURCE_EXTS:
                if m.size > MAX_SOURCE_BYTES:
                    skipped.append(rel)
                    continue
            elif ext in DATA_EXTS:
                if m.size > MAX_DATA_BYTES:
                    skipped.append(rel)
                    continue
            else:
                continue
            target = os.path.join(dest, *rel.split("/"))
            if not os.path.abspath(target).startswith(os.path.abspath(dest)):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            try:
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with open(target, "wb") as out:
                    out.write(fobj.read())
                kept.append(rel)
            except Exception:
                continue
    return kept, skipped


def fetch_one(c: dict) -> dict:
    full = c["full_name"]
    slug = full.replace("/", "__")
    dest = os.path.join(SRC_DIR, slug)
    rec = {
        "full_name": full,
        "html_url": c["html_url"],
        "query": c["query"],
        "rank": c.get("rank"),
        "stars": c.get("stars"),
        "license": c.get("license"),
        "branch": c.get("default_branch"),
        "pushed_at": c.get("pushed_at"),
        "size_kb": c.get("size_kb"),
        "description": c.get("description"),
    }
    sha, method = resolve_sha(full, c.get("default_branch") or "main")
    rec["sha"] = sha
    rec["sha_method"] = method
    if not sha:
        rec["status"] = "sha_unresolved"
        return rec
    try:
        blob = download_tarball(full, sha)
    except Exception as e:  # noqa: BLE001
        rec["status"] = f"download_failed: {type(e).__name__}"
        return rec
    rec["tarball_bytes"] = len(blob)
    kept, skipped = extract(blob, dest)
    rec["n_py"] = sum(1 for k in kept if k.endswith(".py"))
    rec["n_kept"] = len(kept)
    rec["n_skipped_big"] = len(skipped)
    rec["kept_py"] = sorted(k for k in kept if k.endswith(".py"))
    rec["status"] = "ok"
    return rec


def main() -> int:
    with open(CAND_PATH, encoding="utf-8") as f:
        cands = json.load(f)["candidates"]
    frame = []
    per_q: dict[str, int] = {}
    for c in cands:  # candidates.json is sorted by stars desc, then name
        q = c["query"]
        if q not in FRAME_QUERIES:
            continue
        cap = TOP_PER_QUERY.get(q)
        if cap is not None and per_q.get(q, 0) >= cap:
            continue
        per_q[q] = per_q.get(q, 0) + 1
        frame.append(c)
    print(f"application-query frame: {len(frame)} candidates", flush=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    recs: dict[str, dict] = {}
    if os.path.exists(REPOS_PATH):
        with open(REPOS_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    recs[r["full_name"]] = r
    todo = [c for c in frame if recs.get(c["full_name"], {}).get("status") != "ok"]
    done = 0
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_one, c): c for c in todo}
        for fut in cf.as_completed(futs):
            c = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"full_name": c["full_name"], "status": f"error: {type(e).__name__}: {e}"}
            recs[c["full_name"]] = rec
            done += 1
            if done % 5 == 0 or done == len(todo):
                print(f"  fetched {done}/{len(todo)}", flush=True)
    order = {c["full_name"]: i for i, c in enumerate(frame)}
    with open(REPOS_PATH, "w", encoding="utf-8", newline="\n") as f:
        for full in sorted(recs, key=lambda x: order.get(x, 10**6)):
            f.write(json.dumps(recs[full], ensure_ascii=False) + "\n")
    ok = sum(1 for r in recs.values() if r.get("status") == "ok")
    print(f"repos with snapshot: {ok}/{len(frame)}; scratch dir: {WORK}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
