"""A4 Q2(c): new tests for the changed code (CalibratedEmbeddingRetriever, V2).
REQ: R3, R6, R11, R16."""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hybrid_search.ai.calibrated_adapter import CalibratedEmbeddingRetriever
from hybrid_search.ai.embedding import IndexManifest, VectorIndex
from hybrid_search.ai.factory import build_retriever
from hybrid_search.ai.interface import SemanticError
from hybrid_search.ai.local_adapter import LocalEmbeddingRetriever

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.slow


class FixedEncoder:
    """Encoder stub returning one fixed vector (lets tests control the geometry)."""

    model_id, dimension = "stub-model", 3

    def __init__(self, vec):
        self.vec = np.asarray(vec, dtype=np.float32)

    def encode(self, text):
        return self.vec


def stub_index(rows, ids=None):
    ids = ids or [f"ds-{i}" for i in range(len(rows))]
    m = IndexManifest("stub-model", "stub", 3, "hash")
    return VectorIndex(ids, np.asarray(rows, dtype=np.float32).reshape(len(ids), 3), m)


def test_tc40_boundary_zero_spread_and_threshold(make_coord, settings):
    # (a) every record equally similar: std = 0 must not divide by zero; all scores 0.0
    r = CalibratedEmbeddingRetriever(FixedEncoder([1, 0, 0]), stub_index([[1, 0, 0]] * 4))
    res = r.retrieve("anything", 10)
    assert [c.similarity for c in res.candidates] == [0.0] * 4
    assert [c.package_id for c in res.candidates] == ["ds-0", "ds-1", "ds-2", "ds-3"]  # ID tie-break
    # (b) calibrated score exactly at the V2 threshold is accepted (rule >=)
    from hybrid_search.ai.mock_adapter import MockRetriever

    resp = make_coord(MockRetriever([("ds-c", settings.confidence_threshold)])).search({"q": "enterococci"})
    assert "ds-c" in [i.package_id for i in resp.results]


def test_tc41_invalid_input(encoder, full_index, make_coord, settings):
    r = CalibratedEmbeddingRetriever(encoder, full_index, 2.0)
    with pytest.raises(SemanticError) as e:
        r.retrieve("zzqx vvbn", 10)  # no known words
    assert e.value.code == "no_vector"
    with pytest.raises(SemanticError) as e:
        CalibratedEmbeddingRetriever(encoder, full_index, 0)  # invalid configuration
    assert e.value.code == "not_configured"


def test_tc42_malformed_ai_output_stale_index_id(full_repo, make_coord, settings):
    # index built before ds-9999 was purged from the catalogue: the AI returns an unknown ID
    idx = stub_index([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0]], ids=["ds-0001", "ds-9999", "ds-0003"])
    r = CalibratedEmbeddingRetriever(FixedEncoder([1, 0, 0]), idx)
    assert "ds-9999" in [c.package_id for c in r.retrieve("water", 10).candidates]
    resp = make_coord(r, repository=full_repo).search({"q": "enterococci recreational water"})
    assert resp.fallback and resp.fallback_reason == "rejected:unknown_dataset_id"
    assert resp.results and all(i.origin == "keyword" for i in resp.results)


def test_tc47_one_corrupted_vector_does_not_disable_all_queries():
    # A4 defect D-05: one NaN row made mean/std NaN, so EVERY score became NaN
    idx = stub_index(
        [[1, 0, 0], [np.nan, 0, 0], [0, 1, 0], [0.7, 0.7, 0]],
        ids=["ds-0001", "ds-0002", "ds-0003", "ds-0004"],
    )
    res = CalibratedEmbeddingRetriever(FixedEncoder([1, 0, 0]), idx).retrieve("water", 10)
    assert res.candidates and all(np.isfinite(c.similarity) for c in res.candidates)
    assert "ds-0002" not in [c.package_id for c in res.candidates]
    assert res.candidates[0].package_id == "ds-0001"


def test_tc43_ai_timeout_uses_fallback(encoder, full_index, full_repo, make_coord, settings):
    class SlowEncoder:
        model_id, dimension = encoder.model_id, encoder.dimension

        def encode(self, text):
            time.sleep(settings.semantic_deadline_s + 0.3)
            return encoder.encode(text)

    r = CalibratedEmbeddingRetriever(SlowEncoder(), full_index, 2.0)
    resp = make_coord(r, repository=full_repo).search({"q": "enterococci recreational water"})
    assert resp.fallback and resp.fallback_reason == "timeout"
    assert resp.latency_ms < (settings.semantic_deadline_s + 0.25) * 1000 and resp.results


def test_tc44_scores_in_range_and_ranking_same_as_v1(encoder, full_index):
    v1 = LocalEmbeddingRetriever(encoder, full_index)
    v2 = CalibratedEmbeddingRetriever(encoder, full_index, 2.0)
    qs = [
        q["text"] for q in json.loads((ROOT / "data/queries.json").read_text()) if q["group"] != "identifier"
    ]
    for q in qs[:40]:
        a, b = v1.retrieve(q, 50), v2.retrieve(q, 50)
        assert all(-1.0 <= c.similarity <= 1.0 for c in b.candidates)
        assert [c.package_id for c in a.candidates] == [c.package_id for c in b.candidates]
        assert b.extra["raw_cosine"][b.candidates[0].package_id] == pytest.approx(a.candidates[0].similarity)


def test_tc45_rollback_to_v1_by_configuration(encoder, full_index, settings):
    v2 = build_retriever(settings, full_index, encoder)
    v1 = build_retriever(replace(settings, calibration="none"), full_index, encoder)
    assert isinstance(v2, CalibratedEmbeddingRetriever) and isinstance(v1, LocalEmbeddingRetriever)
    assert v2.model_version != v1.model_version and v2.model_version.endswith("|zcal-tanh2")


def test_tc46_empty_index_returns_empty_result(encoder):
    empty = VectorIndex(
        [],
        np.zeros((0, encoder.dimension), dtype=np.float32),
        IndexManifest(encoder.model_id, "p", encoder.dimension, "h"),
    )
    res = CalibratedEmbeddingRetriever(encoder, empty, 2.0).retrieve("water quality", 10)
    assert res.candidates == () and res.confidence == 0.0
