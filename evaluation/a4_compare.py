"""Assignment 4 Q3: run V0, V1 and V2 on the same new test set and save every result.

    git worktree add ../a3-final a3-final          # V0 and V1 code (Assignment 3 as submitted)
    python evaluation/a4_compare.py --a3 ../a3-final --runs 3

V0 = a3-final code, mode=conventional (traditional keyword search, no AI)
V1 = a3-final code, mode=hybrid, its own defaults (raw cosine, threshold 0.55)
V2 = this checkout, mode=hybrid, its defaults (calibrated scores, threshold 0.40)
Each version runs in its own Python process with PYTHONPATH pointing at that version's
src/, so V1 really is the A3 code. Pass rule: docs/a4/evaluation_plan.md (committed first).
Output: reports/a4/results.csv and reports/a4/summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 5
WARMUP = "warm up query not in the test set"


def worker(case_file: str, mode: str, runs: int) -> None:
    """Runs inside the version's own interpreter; prints one JSON line per case and run."""
    import time

    from hybrid_search.bootstrap import build_coordinator
    from hybrid_search.config.settings import Settings

    tmp = tempfile.mkdtemp()
    env = {
        "HYBRID_LOG_PATH": f"{tmp}/s.log",
        "HYBRID_FEEDBACK_DB": f"{tmp}/f.db",
        "HYBRID_CORPUS_PATH": str(ROOT / "data/corpus.json"),
    }
    coord = build_coordinator(Settings.from_env(env))
    cases = json.loads(Path(case_file).read_text())
    coord.search({"q": WARMUP, "mode": mode})
    for run in range(1, runs + 1):
        for c in cases:
            t0 = time.perf_counter()
            resp = coord.search({"q": c["query"], "mode": mode, "filters": c["filters"]})
            ms = (time.perf_counter() - t0) * 1000
            print(
                json.dumps(
                    {
                        "case_id": c["case_id"],
                        "run": run,
                        "ms": ms,
                        "top": [i.package_id for i in resp.results][:K],
                        "fallback": resp.fallback,
                        "fallback_reason": resp.fallback_reason,
                        "mode_used": resp.mode_used,
                        "model_version": resp.model_version,
                        "threshold": coord.s.confidence_threshold,
                    }
                ),
                flush=True,
            )


def passes(case: dict, top: list[str]) -> bool:
    if not case["accepted_concepts"]:
        return len(top) == 0
    return any(case["qrels"].get(pid, 0) == 2 for pid in top[:K])


def p_at_k(case: dict, top: list[str]) -> float:
    return sum(1 for pid in top[:K] if case["qrels"].get(pid, 0) >= 1) / K


def run_version(src: Path, mode: str, runs: int, case_file: Path) -> list[dict]:
    env = {**os.environ, "PYTHONPATH": str(src)}
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        str(case_file),
        "--mode",
        mode,
        "--runs",
        str(runs),
    ]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def git_rev(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a3", default=str(ROOT.parent / "a3-final"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--worker")
    ap.add_argument("--mode")
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.mode, a.runs)
        return
    case_file = ROOT / "data/a4_test_set.json"
    cases = {c["case_id"]: c for c in json.loads(case_file.read_text())}
    a3 = Path(a.a3).resolve()
    plan = [
        ("V0", a3 / "src", "conventional", 1),
        ("V1", a3 / "src", "hybrid", a.runs),
        ("V2", ROOT / "src", "hybrid", a.runs),
    ]
    rows = []
    meta = {}
    for version, src, mode, runs in plan:
        recs = run_version(src, mode, runs, case_file)
        meta[version] = {
            "code": str(src.parent.name),
            "commit": git_rev(src.parent),
            "mode": mode,
            "runs": runs,
            "model_version": recs[0]["model_version"],
            "threshold": recs[0]["threshold"] if mode == "hybrid" else None,
        }
        for r in recs:
            c = cases[r["case_id"]]
            rows.append(
                {
                    "case_id": r["case_id"],
                    "category": c["category"],
                    "query": c["query"],
                    "version": version,
                    "run": r["run"],
                    "output": " ".join(r["top"]),
                    "n_results_top5": len(r["top"]),
                    "pass": int(passes(c, r["top"])),
                    "p_at_5": round(p_at_k(c, r["top"]), 3),
                    "fallback": int(r["fallback"]),
                    "fallback_reason": r["fallback_reason"] or "",
                    "mode_used": r["mode_used"],
                    "response_ms": round(r["ms"], 3),
                }
            )
    out = ROOT / "reports" / "a4"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summarise(rows, cases, meta), indent=1))
    print(json.dumps(summarise(rows, cases, meta)["by_version"], indent=1))


def summarise(rows, cases, meta):
    res = {"meta": meta, "by_version": {}}
    cats = ("common", "rare", "difficult")
    for v in ("V0", "V1", "V2"):
        vr = [r for r in rows if r["version"] == v]
        runs = sorted({r["run"] for r in vr})
        per_run = {run: sum(r["pass"] for r in vr if r["run"] == run) for run in runs}
        r1 = [r for r in vr if r["run"] == 1]
        by_case = {}
        for r in vr:
            by_case.setdefault(r["case_id"], set()).add(r["pass"])
        ms = sorted(r["response_ms"] for r in vr)
        res["by_version"][v] = {
            "pass_run1": per_run[1],
            "pass_per_run": per_run,
            "n_cases": len(r1),
            "pass_rate_run1_pct": round(100 * per_run[1] / len(r1), 1),
            "pass_by_category_run1": {
                c: [
                    sum(r["pass"] for r in r1 if r["category"] == c),
                    sum(1 for r in r1 if r["category"] == c),
                ]
                for c in cats
            },
            "mean_p_at_5_run1": round(statistics.mean(r["p_at_5"] for r in r1), 4),
            "mean_p_at_5_answerable_run1": round(
                statistics.mean(r["p_at_5"] for r in r1 if cases[r["case_id"]]["accepted_concepts"]), 4
            ),
            "consistent_cases": sum(1 for s in by_case.values() if len(s) == 1),
            "identical_outputs_all_runs": sum(
                1 for cid in by_case if len({r["output"] for r in vr if r["case_id"] == cid}) == 1
            ),
            "fallback_cases_run1": sum(r["fallback"] for r in r1),
            "median_ms_all_runs": round(statistics.median(ms), 3),
            "slowest_ms_all_runs": round(max(ms), 3),
            "median_ms_run1": round(statistics.median(r["response_ms"] for r in r1), 3),
            "slowest_ms_run1": round(max(r["response_ms"] for r in r1), 3),
        }
    r1 = {(r["case_id"], r["version"]): r["pass"] for r in rows if r["run"] == 1}
    ids = sorted(cases)
    for a, b in (("V2", "V0"), ("V2", "V1")):
        res[f"{a}_vs_{b}"] = {
            f"{a}_pass_{b}_pass": sum(r1[(i, a)] and r1[(i, b)] for i in ids),
            f"{a}_pass_{b}_fail": sum(r1[(i, a)] and not r1[(i, b)] for i in ids),
            f"{a}_fail_{b}_pass": sum(not r1[(i, a)] and r1[(i, b)] for i in ids),
            f"{a}_fail_{b}_fail": sum(not r1[(i, a)] and not r1[(i, b)] for i in ids),
        }
    return res


if __name__ == "__main__":
    main()
