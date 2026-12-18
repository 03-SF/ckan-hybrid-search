"""Select the provider from configuration only (TC-10)."""

from __future__ import annotations

from hybrid_search.ai.interface import SemanticError


def build_retriever(settings, index, encoder=None):
    if settings.provider == "spacy_local":
        if getattr(settings, "calibration", "none") == "zscore":  # A4 V2 (E6)
            from hybrid_search.ai.calibrated_adapter import CalibratedEmbeddingRetriever

            return CalibratedEmbeddingRetriever(encoder, index, settings.calibration_scale)
        from hybrid_search.ai.local_adapter import LocalEmbeddingRetriever

        return LocalEmbeddingRetriever(encoder, index)
    if settings.provider == "http":
        from hybrid_search.ai.http_adapter import HttpEmbeddingRetriever

        return HttpEmbeddingRetriever(
            settings.remote_url, settings.remote_api_key, index, timeout_s=settings.semantic_deadline_s
        )
    if settings.provider == "mock":
        from hybrid_search.ai.mock_adapter import MockRetriever

        return MockRetriever()
    raise SemanticError("unknown_provider", settings.provider)
