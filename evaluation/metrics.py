"""Ranking metrics. Gain for nDCG is 2^label - 1 with log2 discount.
Precision/MRR/Recall treat labels 1 and 2 as relevant."""

from __future__ import annotations

import math


def dcg(labels: list[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(labels))


def ndcg_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10) -> float:
    gains = [qrels.get(pid, 0) for pid in ranked[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def precision_at_k(ranked: list[str], qrels: dict[str, int], k: int = 5) -> float:
    return sum(1 for pid in ranked[:k] if qrels.get(pid, 0) >= 1) / k


def mrr_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10) -> float:
    for i, pid in enumerate(ranked[:k], start=1):
        if qrels.get(pid, 0) >= 1:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10) -> float:
    rel = {p for p, g in qrels.items() if g >= 1}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / min(len(rel), k)
