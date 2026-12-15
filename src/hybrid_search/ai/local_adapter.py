"""Local semantic retriever: pretrained vectors computed in-process (R9)."""

from __future__ import annotations

import time

import numpy as np

from hybrid_search.ai.interface import SemanticCandidate, SemanticError, SemanticResult


class LocalEmbeddingRetriever:
    def __init__(self, encoder, index):
        if encoder.model_id != index.manifest.model_id or encoder.dimension != index.manifest.dimension:
            raise SemanticError("incompatible_index", "encoder and index manifest differ")
        self._encoder = encoder
        self._index = index
        self.model_version = index.manifest.version

    def health(self) -> bool:
        return len(self._index.ids) > 0

    def retrieve(self, query: str, depth: int) -> SemanticResult:
        start = time.perf_counter()
        qv = self._encoder.encode(query)
        if not np.any(qv):
            raise SemanticError("no_vector", "query has no in-vocabulary terms")
        hits = self._index.top_k(qv, depth)
        cands = tuple(SemanticCandidate(pid, sim) for pid, sim in hits)
        return SemanticResult(
            candidates=cands,
            confidence=max((c.similarity for c in cands), default=0.0),
            model_version=self.model_version,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
