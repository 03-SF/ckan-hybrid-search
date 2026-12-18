"""Wire the components together from Settings (composition root)."""

from __future__ import annotations

from hybrid_search.ai.embedding import SifVectorEncoder, SpacyVectorEncoder, VectorIndex
from hybrid_search.ai.factory import build_retriever
from hybrid_search.ai.interface import SemanticError
from hybrid_search.data_access.feedback_store import FeedbackStore
from hybrid_search.data_access.lexical_search import BM25Index
from hybrid_search.data_access.repository import CatalogueRepository
from hybrid_search.logging_setup import get_logger
from hybrid_search.rules.candidate_gate import is_visible
from hybrid_search.rules.privacy import build_embedding_text
from hybrid_search.services.coordinator import HybridSearchCoordinator

_ENCODERS: dict[str, SpacyVectorEncoder] = {}


def get_encoder(model_name: str) -> SpacyVectorEncoder:
    if model_name not in _ENCODERS:
        _ENCODERS[model_name] = SpacyVectorEncoder(model_name)
    return _ENCODERS[model_name]


def build_encoder(settings, texts: dict[str, str]):
    """Return the configured encoder; the SIF encoder is fitted on the catalogue texts."""
    base = get_encoder(settings.model_name)
    if settings.encoder == "mean":
        return base
    if settings.encoder == "sif":
        return SifVectorEncoder(base).fit([texts[k] for k in sorted(texts)])
    raise ValueError(f"unknown encoder {settings.encoder!r}")


def embedding_texts(repo: CatalogueRepository) -> dict[str, str]:
    """Only public, active records are embedded (A2 storage rule)."""
    return {r["id"]: build_embedding_text(r) for r in repo.all() if is_visible(r)}


def build_coordinator(settings, repo=None, retriever=None, store=None):
    repo = repo or CatalogueRepository.from_json(settings.corpus_path)
    lexical = BM25Index(repo.all())
    logger = get_logger(settings.log_path)
    store = store if store is not None else FeedbackStore(settings.feedback_db)
    if retriever is None and settings.ai_enabled:
        try:
            texts = embedding_texts(repo)
            encoder = build_encoder(settings, texts) if settings.provider != "mock" else None
            index = VectorIndex.build(texts, encoder) if encoder else None
            retriever = build_retriever(settings, index, encoder)
        except (SemanticError, OSError, ImportError, ValueError) as exc:
            logger.info("ai_disabled_at_startup", extra={"fields": {"error": type(exc).__name__}})
            retriever = None
    return HybridSearchCoordinator(settings, repo, lexical, retriever, store, logger)
