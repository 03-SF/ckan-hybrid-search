"""Deterministic mock provider for repeatable tests and failure injection."""

from __future__ import annotations

import time

from hybrid_search.ai.interface import SemanticCandidate, SemanticError, SemanticResult


class MockRetriever:
    def __init__(
        self,
        candidates=None,
        model_version="mock-1",
        delay_s=0.0,
        error: str | None = None,
        raw_override=None,
    ):
        self.candidates = list(candidates or [])  # [(package_id, similarity)]
        self.model_version = model_version
        self.delay_s = delay_s
        self.error = error
        self.raw_override = raw_override  # return this object as-is
        self.calls: list[str] = []

    def health(self) -> bool:
        return self.error is None

    def retrieve(self, query: str, depth: int):
        self.calls.append(query)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error:
            raise SemanticError(self.error)
        if self.raw_override is not None:
            return self.raw_override
        cands = tuple(SemanticCandidate(p, s) for p, s in self.candidates[:depth])
        return SemanticResult(
            cands, max((c.similarity for c in cands), default=0.0), self.model_version, self.delay_s * 1000
        )
