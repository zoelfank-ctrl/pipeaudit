"""Collect candidate real repositories for the LeakBench R-stratum pre-run.

The sampling frame is a fixed set of GitHub repository-search queries (no code
search, no authentication).  Each query is sorted by stars, restricted to small
Python repositories, and the raw response is stored so the sample can be
reconstructed from the saved file even if GitHub rankings change later.

Usage (from the repository root)::

    python -m benchmark.r_prescreen.collect

Writes:
    benchmark/r_prescreen/candidates_raw.json   raw API items per query
    benchmark/r_prescreen/candidates.json       filtered, de-duplicated candidates
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(HERE, "candidates_raw.json")
CAND_PATH = os.path.join(HERE, "candidates.json")

# Queries were chosen to reach *application* repositories ("projects", "tutorials",
# "data science") rather than libraries; libraries rarely contain runnable
# scripts that fit a model and report a metric.
QUERIES = [
    {
        "id": "Q1",
        "q": "scikit-learn in:readme language:python stars:10..800 size:100..4000 archived:false",
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q2",
        "q": '"machine learning" "project" in:readme language:python stars:10..800 size:100..4000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q3",
        "q": '"data science" "machine learning" in:readme language:python stars:10..800 size:100..4000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q4",
        "q": '"classification" "sklearn" in:readme language:python stars:5..500 size:100..3000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q5",
        "q": '"titanic" "machine learning" language:python stars:10..500 size:100..3000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q6",
        "q": '"customer churn" language:python stars:5..500 size:100..3000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q7",
        "q": '"house price" prediction language:python stars:5..500 size:100..3000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q8",
        "q": '"prediction" "scikit-learn" "train_test_split" in:readme language:python stars:5..300 size:100..3000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q9",
        "q": 'topic:machine-learning-projects language:python stars:5..1000 size:100..4000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q10",
        "q": '"kaggle" "scikit-learn" in:readme language:python stars:10..500 size:100..3000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q11",
        "q": "churn prediction in:name,description language:python stars:3..500 size:50..2000 archived:false",
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q12",
        "q": "house price prediction in:name,description language:python stars:3..500 size:50..2000 archived:false",
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q13",
        "q": "titanic in:name,description language:python stars:5..800 size:50..2000 archived:false",
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q14",
        "q": "machine learning project in:name,description language:python stars:5..600 size:100..2000 archived:false",
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q15",
        "q": "diabetes prediction in:name,description language:python stars:3..500 size:50..2000 archived:false",
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q16",
        "q": '"fraud detection" in:name,description language:python stars:3..500 size:50..2500 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q17",
        "q": '"loan" prediction in:name,description language:python stars:3..500 size:50..2000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q18",
        "q": '"disease prediction" in:name,description language:python stars:3..500 size:50..2000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q19",
        "q": '"student performance" prediction in:name,description language:python stars:3..500 size:50..2000 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
    {
        "id": "Q20",
        "q": '"sentiment analysis" sklearn in:name,description,readme language:python stars:3..500 size:100..2500 archived:false',
        "sort": "stars",
        "per_page": 40,
    },
]

MIN_SIZE_KB = 30
MAX_SIZE_KB = 4000
MIN_STARS = 3
# License is recorded but not required: the pre-run only analyses repositories
# locally and never redistributes them; 73% of small application repositories
# carry no licence file at all.
REQUIRE_LICENSE = False
UA = "pipeaudit-leakbench-research"


def _get(url: str, tries: int = 5) -> dict:
    last = None
    for k in range(tries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": UA,
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (403, 429):
                wait = int(e.headers.get("Retry-After") or (25 * (k + 1)))
                print(f"  HTTP {e.code}; sleeping {wait}s before retry", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception as e:  # network hiccup
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"GET failed after {tries} tries: {url}: {last}")


def _item(it: dict, qid: str) -> dict:
    lic = it.get("license") or {}
    return {
        "query": qid,
        "full_name": it["full_name"],
        "html_url": it["html_url"],
        "clone_url": it["clone_url"],
        "description": (it.get("description") or "").strip(),
        "stars": it.get("stargazers_count"),
        "size_kb": it.get("size"),
        "forks": it.get("forks_count"),
        "language": it.get("language"),
        "license": lic.get("spdx_id"),
        "default_branch": it.get("default_branch"),
        "pushed_at": it.get("pushed_at"),
        "archived": it.get("archived"),
        "fork": it.get("fork"),
        "topics": it.get("topics") or [],
    }


def collect() -> tuple[list, list]:
    raw = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "queries": [],
    }
    cached = {}
    if os.path.exists(RAW_PATH):
        try:
            with open(RAW_PATH, encoding="utf-8") as f:
                prev = json.load(f)
            cached = {q["q"]: q for q in prev.get("queries", [])}
            raw["fetched_at"] = prev.get("fetched_at", raw["fetched_at"])
        except Exception:
            cached = {}
    for q in QUERIES:
        if q["q"] in cached and cached[q["q"]].get("items"):
            raw["queries"].append(cached[q["q"]])
            print(f"[{q['id']}] cached: {q['q']} ({len(cached[q['q']]['items'])} items)", flush=True)
            continue
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {
                "q": q["q"],
                "sort": q["sort"],
                "order": "desc",
                "per_page": q["per_page"],
            }
        )
        print(f"[{q['id']}] {q['q']}", flush=True)
        d = _get(url)
        items = [_item(it, q["id"]) for it in d.get("items", [])]
        item_q = {
            "id": q["id"],
            "q": q["q"],
            "sort": q["sort"],
            "per_page": q["per_page"],
            "total_count": d.get("total_count"),
            "items": items,
        }
        raw["queries"].append(item_q)
        cached[q["q"]] = item_q
        # persist after every query so an interrupted run resumes where it stopped
        with open(RAW_PATH, "w", encoding="utf-8", newline="\n") as f:
            json.dump(raw, f, indent=1, ensure_ascii=False)
        print(f"  got {len(items)} items (total_count={d.get('total_count')})", flush=True)
        time.sleep(8)  # stay clear of the 10 requests/minute search limit

    by_name: dict[str, dict] = {}
    for qb in raw["queries"]:
        for it in qb["items"]:
            by_name.setdefault(it["full_name"], it)

    cands = []
    for it in by_name.values():
        if it.get("fork") or it.get("archived"):
            continue
        if it.get("language") != "Python":
            continue
        if not (MIN_SIZE_KB <= (it.get("size_kb") or 0) <= MAX_SIZE_KB):
            continue
        if (it.get("stars") or 0) < MIN_STARS:
            continue
        if REQUIRE_LICENSE and not it.get("license"):
            continue
        cands.append(it)
    cands.sort(key=lambda x: (-(x["stars"] or 0), x["full_name"]))
    for i, it in enumerate(cands, 1):
        it["rank"] = i

    with open(RAW_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(raw, f, indent=1, ensure_ascii=False)
    with open(CAND_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "generated_at": raw["fetched_at"],
                "filters": {
                    "min_size_kb": MIN_SIZE_KB,
                    "max_size_kb": MAX_SIZE_KB,
                    "min_stars": MIN_STARS,
                    "license_required": REQUIRE_LICENSE,
                    "language": "Python",
                    "forks_excluded": True,
                    "archived_excluded": True,
                },
                "count": len(cands),
                "candidates": cands,
            },
            f,
            indent=1,
            ensure_ascii=False,
        )
    print(f"raw repos={len(by_name)}  candidates after filters={len(cands)}", flush=True)
    return cands, raw


if __name__ == "__main__":
    collect()
