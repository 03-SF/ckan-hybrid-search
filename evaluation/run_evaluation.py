"""Full-scale evaluation: baselines vs AI on the same queries.

    python evaluation/run_evaluation.py --split test --seed 2026 --out reports/eval
    python evaluation/run_evaluation.py --tune          # grid search on dev split only

Methods
  conventional : CKAN-default dismax BM25 (no synonyms)       [traditional]
  synonym      : same + curated query-time synonyms            [improved non-AI]
  embedding    : semantic retriever only                       [AI only]
  hybrid       : production coordinator (RRF + threshold gate) [AI-augmented]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import resource
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evaluation.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k  # noqa: E402
from hybrid_search.ai.embedding import VectorIndex  # noqa: E402
from hybrid_search.ai.local_adapter import LocalEmbeddingRetriever  # noqa: E402
from hybrid_search.bootstrap import build_encoder, embedding_texts  # noqa: E402
from hybrid_search.config.settings import Settings  # noqa: E402
from hybrid_search.data_access.lexical_search import BM25Index, load_synonyms  # noqa: E402
from hybrid_search.data_access.repository import CatalogueRepository  # noqa: E402
from hybrid_search.rules.candidate_gate import gate  # noqa: E402
from hybrid_search.services.coordinator import HybridSearchCoordinator  # noqa: E402

METHODS = ["conventional", "synonym", "embedding", "hybrid"]
TUNE_THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
K = 10


class Harness:
    def __init__(self, settings: Settings):
        self.s = settings
        self.repo = CatalogueRepository.from_json(ROOT / settings.corpus_path)
        texts = embedding_texts(self.repo)
        t0 = time.perf_counter()
        self.encoder = build_encoder(settings, texts)
        self.model_load_s = time.perf_counter() - t0
        tracemalloc.start()
        t0 = time.perf_counter()
        self.index = VectorIndex.build(texts, self.encoder)
        self.index_build_s = time.perf_counter() - t0
        _, self.index_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.lexical = BM25Index(self.repo.all())
        self.synonyms = load_synonyms(json.loads((ROOT / settings.synonyms_path).read_text()))
        self.retriever = LocalEmbeddingRetriever(self.encoder, self.index)

    def coordinator(self, threshold: float, rrf_k: int) -> HybridSearchCoordinator:
        s = Settings(**{**self.s.__dict__, "confidence_threshold": threshold, "rrf_k": rrf_k})
        return HybridSearchCoordinator(s, self.repo, self.lexical, self.retriever, None, None)

    def run(self, method: str, q: dict, coord=None) -> list[str]:
        f = q["filters"]
        if method == "conventional":
            hits = self.lexical.search(q["text"], self.s.candidate_depth)
            return gate([p for p, _ in hits], self.repo, f)[:K]
        if method == "synonym":
            hits = self.lexical.search(q["text"], self.s.candidate_depth, self.synonyms)
            return gate([p for p, _ in hits], self.repo, f)[:K]
        if method == "embedding":
            try:
                res = self.retriever.retrieve(q["text"], self.s.candidate_depth)
            except Exception:
                return []
            return gate([c.package_id for c in res.candidates], self.repo, f)[:K]
        if method == "hybrid":
            resp = coord.search({"q": q["text"], "mode": "hybrid", "filters": f})
            return [it.package_id for it in resp.results][:K]
        raise ValueError(method)


def score(ranked: list[str], q: dict) -> dict:
    qr = q["qrels"]
    return {
        "ndcg10": ndcg_at_k(ranked, qr, 10),
        "p5": precision_at_k(ranked, qr, 5),
        "mrr10": mrr_at_k(ranked, qr, 10),
        "recall10": recall_at_k(ranked, qr, 10),
        "n_returned": len(ranked),
    }


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(diffs: list[float], seed: int, n: int = 10000) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(mean([rng.choice(diffs) for _ in diffs]) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def evaluate(h: Harness, queries: list[dict], threshold: float, rrf_k: int, repeats: int = 1):
    coord = h.coordinator(threshold, rrf_k)
    rows, timings = [], {m: [] for m in METHODS}
    for rep in range(repeats):
        for q in queries:
            for m in METHODS:
                t0 = time.perf_counter()
                ranked = h.run(m, q, coord)
                timings[m].append((time.perf_counter() - t0) * 1000)
                if rep == 0:
                    rows.append(
                        {
                            "qid": q["qid"],
                            "group": q["group"],
                            "split": q["split"],
                            "query": q["text"],
                            "method": m,
                            "ranked": ranked,
                            **score(ranked, q),
                        }
                    )
    return rows, timings


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for m in METHODS:
        mr = [r for r in rows if r["method"] == m]
        ranked_q = [r for r in mr if r["group"] != "no_answer"]
        na = [r for r in mr if r["group"] == "no_answer"]
        out[m] = {
            "n_queries": len(ranked_q),
            **{k: mean([r[k] for r in ranked_q]) for k in ("ndcg10", "p5", "mrr10", "recall10")},
            "no_answer_queries": len(na),
            "no_answer_with_results": sum(1 for r in na if r["n_returned"] > 0),
            "no_answer_mean_returned": mean([r["n_returned"] for r in na]) if na else None,
            "by_group": {},
        }
        for g in sorted({r["group"] for r in ranked_q}):
            gr = [r for r in ranked_q if r["group"] == g]
            out[m]["by_group"][g] = {
                "n": len(gr),
                "ndcg10": mean([r["ndcg10"] for r in gr]),
                "p5": mean([r["p5"] for r in gr]),
            }
    return out


def tune(h: Harness, queries: list[dict]) -> list[dict]:
    dev = [q for q in queries if q["split"] == "dev" and q["group"] != "no_answer"]
    grid = []
    for th in TUNE_THRESHOLDS:
        for k in (10, 30, 60):
            coord = h.coordinator(th, k)
            nd = mean([ndcg_at_k(h.run("hybrid", q, coord), q["qrels"]) for q in dev])
            grid.append({"threshold": th, "rrf_k": k, "dev_ndcg10": nd})
    return grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="reports/eval")
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed)
    os.chdir(ROOT)
    s = Settings.from_env({})
    h = Harness(s)
    queries = json.loads((ROOT / "data/queries.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.tune:
        grid = tune(h, queries)
        (out / "dev_tuning_grid.json").write_text(json.dumps(grid, indent=1))
        best = max(grid, key=lambda g: (round(g["dev_ndcg10"], 6), g["threshold"]))
        print(json.dumps(best))
        return
    qs = queries if a.split == "all" else [q for q in queries if q["split"] == a.split]
    rows, timings = evaluate(h, qs, s.confidence_threshold, s.rrf_k, a.repeats)
    summary = summarise(rows)
    by = {(r["qid"], r["method"]): r for r in rows}
    ranked_qids = [q["qid"] for q in qs if q["group"] != "no_answer"]
    stats = {}
    for base in ("conventional", "synonym"):
        diffs = [by[(qid, "hybrid")]["ndcg10"] - by[(qid, base)]["ndcg10"] for qid in ranked_qids]
        lo, hi = bootstrap_ci(diffs, a.seed)
        stats[f"hybrid_minus_{base}"] = {
            "mean_diff_ndcg10": mean(diffs),
            "ci95": [lo, hi],
            "wins": sum(d > 1e-9 for d in diffs),
            "ties": sum(abs(d) <= 1e-9 for d in diffs),
            "losses": sum(d < -1e-9 for d in diffs),
            "relative_gain_pct": (100 * mean(diffs) / summary[base]["ndcg10"])
            if summary[base]["ndcg10"]
            else None,
        }
    exact = [qid for qid in ranked_qids if by[(qid, "hybrid")]["group"] == "exact"]
    stats["exact_subset_p5"] = {m: mean([by[(qid, m)]["p5"] for qid in exact]) for m in METHODS}
    lat = {
        m: {
            "n": len(t),
            "mean_ms": statistics.mean(t),
            "p50_ms": statistics.median(t),
            "p95_ms": sorted(t)[int(0.95 * len(t)) - 1],
            "max_ms": max(t),
        }
        for m, t in timings.items()
    }
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "seed": a.seed,
        "split": a.split,
        "n_queries": len(qs),
        "n_records": len(h.repo),
        "n_indexed": len(h.index.ids),
        "model": h.index.manifest.version,
        "threshold": s.confidence_threshold,
        "rrf_k": s.rrf_k,
        "depth": s.candidate_depth,
        "model_load_s": h.model_load_s,
        "index_build_s": h.index_build_s,
        "index_build_peak_mb": h.index_peak_bytes / 1e6,
        "index_matrix_mb": h.index.matrix.nbytes / 1e6,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "api_cost_usd": 0.0,
    }
    (out / "summary.json").write_text(
        json.dumps({"env": env, "summary": summary, "stats": stats, "latency": lat}, indent=1)
    )
    with open(out / "per_query.csv", "w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "qid",
                "group",
                "split",
                "query",
                "method",
                "ndcg10",
                "p5",
                "mrr10",
                "recall10",
                "n_returned",
                "ranked",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow({**r, "ranked": " ".join(r["ranked"])})
    for m in METHODS:
        x = summary[m]
        print(
            f"{m:13s} nDCG@10={x['ndcg10']:.3f} P@5={x['p5']:.3f} MRR={x['mrr10']:.3f} "
            f"R@10={x['recall10']:.3f} no-answer-with-results={x['no_answer_with_results']}/"
            f"{x['no_answer_queries']} p95={lat[m]['p95_ms']:.1f}ms"
        )
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
