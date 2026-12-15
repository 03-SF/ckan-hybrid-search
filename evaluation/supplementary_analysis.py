"""Supplementary analyses run AFTER the main configuration was fixed.

1. Threshold sensitivity of the hybrid on the test split (not used for tuning).
2. Error-reduction experiment on the DEV split only: embedding text without
   the region/date suffix that the error analysis identified as a cause.

    python evaluation/supplementary_analysis.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evaluation.metrics import ndcg_at_k  # noqa: E402
from evaluation.run_evaluation import Harness, mean  # noqa: E402
from hybrid_search.ai.embedding import VectorIndex  # noqa: E402
from hybrid_search.ai.local_adapter import LocalEmbeddingRetriever  # noqa: E402
from hybrid_search.config.settings import Settings  # noqa: E402
from hybrid_search.rules.candidate_gate import is_visible  # noqa: E402
from hybrid_search.rules.privacy import build_embedding_text  # noqa: E402

_SUFFIX = re.compile(r"\s+-\s+[A-Z][A-Za-z ]+(\s\d{4}-\d{4})?$")


def hybrid_scores(h: Harness, queries, threshold):
    coord = h.coordinator(threshold, h.s.rrf_k)
    ranked = [q for q in queries if q["group"] != "no_answer"]
    na = [q for q in queries if q["group"] == "no_answer"]
    nd = mean([ndcg_at_k(h.run("hybrid", q, coord), q["qrels"]) for q in ranked])
    fp = sum(1 for q in na if h.run("hybrid", q, coord))
    return nd, fp, len(na)


def main() -> None:
    h = Harness(Settings.from_env({}))
    qs = json.loads((ROOT / "data/queries.json").read_text())
    test = [q for q in qs if q["split"] == "test"]
    dev = [q for q in qs if q["split"] == "dev"]
    out = {"threshold_sensitivity_test": []}
    for th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        nd, fp, n = hybrid_scores(h, test, th)
        out["threshold_sensitivity_test"].append({"threshold": th, "ndcg10": nd, "no_answer_with_results": fp,
                                                  "no_answer_queries": n})
    base_nd, base_fp, n = hybrid_scores(h, dev, h.s.confidence_threshold)
    texts = {}
    for r in h.repo.all():
        if is_visible(r):
            r = {**r, "title": _SUFFIX.sub("", r["title"])}
            texts[r["id"]] = build_embedding_text(r)
    h.retriever = LocalEmbeddingRetriever(h.encoder, VectorIndex.build(texts, h.encoder))
    nd, fp, _ = hybrid_scores(h, dev, h.s.confidence_threshold)
    out["dev_region_suffix_removed"] = {"baseline_dev_ndcg10": base_nd, "baseline_dev_no_answer_fp": base_fp,
                                        "variant_dev_ndcg10": nd, "variant_dev_no_answer_fp": fp,
                                        "dev_no_answer_queries": n}
    dest = ROOT / "reports" / "eval" / "supplementary.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
