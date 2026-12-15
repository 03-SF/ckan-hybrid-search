"""Provider-independent contract for the semantic retrieval component.

Business modules depend only on this file. Any provider (local spaCy
vectors, a remote HTTP service, a test mock) must return SemanticResult.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


class SemanticError(Exception):
    """Handled failure of the AI component. `code` is safe to log."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class SemanticCandidate:
    package_id: str
    similarity: float


@dataclass(frozen=True)
class SemanticResult:
    """Standard result object (TC-09).

    candidates  - the prediction: ranked dataset IDs with cosine similarity
    confidence  - highest similarity in the list (NOT a calibrated probability)
    model_version - identifier of the model/index pair that produced it
    latency_ms  - time spent inside the provider
    """

    candidates: tuple[SemanticCandidate, ...]
    confidence: float
    model_version: str
    latency_ms: float
    extra: dict = field(default_factory=dict)


@runtime_checkable
class SemanticRetriever(Protocol):
    model_version: str

    def retrieve(self, query: str, depth: int) -> SemanticResult:
        ...

    def health(self) -> bool:
        ...
