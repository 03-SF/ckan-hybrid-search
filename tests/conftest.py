"""Shared fixtures. Mock providers keep most tests deterministic; tests
marked 'slow' load the real pretrained model."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.config.settings import Settings
from hybrid_search.data_access.feedback_store import FeedbackStore
from hybrid_search.data_access.lexical_search import BM25Index
from hybrid_search.data_access.repository import CatalogueRepository
from hybrid_search.logging_setup import get_logger
from hybrid_search.services.coordinator import HybridSearchCoordinator

ROOT = Path(__file__).resolve().parents[1]


def rec(pid, title, org="sea", fmt="CSV", state="active", private=False, notes="", tags=()):
    return {
        "id": pid,
        "name": pid,
        "identifier": pid.upper(),
        "title": title,
        "notes": notes,
        "tags": list(tags),
        "organization": org,
        "organization_title": f"Org {org}",
        "resources": [{"format": fmt, "name": f"{pid} {fmt}", "description": ""}],
        "spatial_coverage": "Gippsland",
        "temporal_coverage": {"start": 2000, "end": 2020},
        "state": state,
        "private": private,
        "maintainer": "Alex Example",
        "maintainer_email": "alex@example.org",
        "metadata_modified": "2025-01-01T00:00:00",
    }


@pytest.fixture
def records():
    return [
        rec("ds-a", "Recreational water quality enterococci sampling", tags=["recreational-water"]),
        rec("ds-b", "Bathing site microbial water quality", org="sea", fmt="API"),
        rec("ds-c", "Groundwater bore water level observations", org="wro", fmt="SHP"),
        rec("ds-d", "Private enterococci research extract", private=True),
        rec("ds-e", "Deleted enterococci archive", state="deleted"),
        rec("ds-f", "Streamflow discharge at gauging stations", org="mwu"),
    ]


@pytest.fixture
def repo(records):
    return CatalogueRepository(records)


@pytest.fixture
def settings(tmp_path):
    return Settings(
        log_path=str(tmp_path / "search.log"),
        feedback_db=":memory:",
        hmac_secret="test-secret",
        semantic_deadline_s=0.5,
    )  # A4: threshold no longer pinned to 0.55; each version uses its own default


@pytest.fixture
def store():
    return FeedbackStore(":memory:")


@pytest.fixture
def make_coord(repo, settings, store):
    def _make(retriever=None, settings_override=None, repository=None):
        s = settings_override or settings
        r = repository if repository is not None else repo
        name = f"test-{id(s)}-{id(retriever)}"
        logger = get_logger(s.log_path, name=name)
        return HybridSearchCoordinator(s, r, BM25Index(r.all()), retriever, store, logger)

    return _make


@pytest.fixture
def mock_ok():
    return MockRetriever([("ds-b", 0.80), ("ds-a", 0.70), ("ds-d", 0.69), ("ds-f", 0.40)])


def read_log(path) -> list[dict]:
    for h in logging.root.manager.loggerDict.values():
        if isinstance(h, logging.Logger):
            for hd in h.handlers:
                hd.flush()
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture(scope="session")
def encoder():
    from hybrid_search.ai.embedding import SpacyVectorEncoder

    return SpacyVectorEncoder("en_core_web_md")


@pytest.fixture(scope="session")
def full_repo():
    return CatalogueRepository.from_json(ROOT / "data/corpus.json")


@pytest.fixture(scope="session")
def full_index(encoder, full_repo):
    from hybrid_search.ai.embedding import VectorIndex
    from hybrid_search.bootstrap import embedding_texts

    return VectorIndex.build(embedding_texts(full_repo), encoder)


@pytest.fixture
def real_coord(encoder, full_index, full_repo, settings, store):
    from hybrid_search.ai.factory import build_retriever

    retr = build_retriever(settings, full_index, encoder)  # A4: the configured module (V2)
    logger = get_logger(settings.log_path, name=f"real-{id(settings)}")
    return HybridSearchCoordinator(settings, full_repo, BM25Index(full_repo.all()), retr, store, logger)
