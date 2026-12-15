"""Group C - AI component and adapter. REQ: R3, R6, R11, R16."""

import threading
from dataclasses import replace

import pytest

from hybrid_search.ai.embedding import VectorIndex
from hybrid_search.ai.factory import build_retriever
from hybrid_search.ai.interface import SemanticCandidate, SemanticError, SemanticResult, SemanticRetriever
from hybrid_search.ai.local_adapter import LocalEmbeddingRetriever
from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.bootstrap import embedding_texts
from scripts.fake_embedding_server import serve
from tests.conftest import read_log


@pytest.fixture
def small_index(encoder, repo):
    return VectorIndex.build(embedding_texts(repo), encoder)


@pytest.fixture
def fake_server(encoder):
    servers = []

    def start(key="good-key", delay_s=0.0, mode="ok"):
        srv = serve(encoder, key, 0, delay_s, mode)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


@pytest.mark.slow
def test_tc09_adapter_returns_standard_result(encoder, small_index):
    r = LocalEmbeddingRetriever(encoder, small_index)
    assert isinstance(r, SemanticRetriever)
    res = r.retrieve("beach swimming germs", 5)
    assert isinstance(res, SemanticResult)
    assert res.candidates and all(isinstance(c, SemanticCandidate) for c in res.candidates)
    assert res.confidence == max(c.similarity for c in res.candidates)
    assert res.model_version.startswith("en_core_web_md-3.8.0|") and res.latency_ms >= 0


@pytest.mark.slow
def test_tc10_provider_swapped_by_configuration_only(encoder, small_index, settings, make_coord, fake_server):
    url = fake_server("good-key")
    versions = []
    for provider in ("spacy_local", "http", "mock"):
        s = replace(settings, provider=provider, remote_url=url, remote_api_key="good-key")
        retriever = build_retriever(s, small_index, encoder)
        if provider == "mock":
            retriever.candidates = [("ds-a", 0.9)]
        resp = make_coord(retriever, s).search({"q": "enterococci bathing water"})
        assert not resp.fallback, resp.fallback_reason
        versions.append(resp.model_version)
    assert len(set(versions)) == 3
    logged = {e.get("model_version") for e in read_log(settings.log_path) if e["event"] == "search"}
    assert set(versions) <= logged


@pytest.mark.parametrize("bad", [0, "not a result", {"candidates": []},
                                 SemanticResult((SemanticCandidate("ds-a", float("nan")),), 0.0, "mock-1", 1.0)])
def test_tc11_malformed_model_response_handled(make_coord, bad):
    coord = make_coord(MockRetriever(raw_override=bad))
    resp = coord.search({"q": "enterococci"})
    assert resp.fallback and resp.fallback_reason.startswith("rejected:")
    assert [i.package_id for i in resp.results] == ["ds-a"]


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["malformed", "json_list"])
def test_tc11_http_invalid_json_handled(small_index, settings, make_coord, fake_server, mode):
    url = fake_server("good-key", mode=mode)
    s = replace(settings, provider="http", remote_url=url, remote_api_key="good-key")
    resp = make_coord(build_retriever(s, small_index), s).search({"q": "enterococci"})
    assert resp.fallback and resp.fallback_reason == "malformed_response"


def test_tc12_high_confidence_semantic_only_accepted(make_coord, settings, store):
    th = settings.confidence_threshold
    coord = make_coord(MockRetriever([("ds-c", th + 0.05)]))
    resp = coord.search({"q": "enterococci"})          # ds-c is not a keyword match
    assert "ds-c" in [i.package_id for i in resp.results]
    assert not resp.review_candidates and store.pending_reviews() == []


def test_tc13_low_confidence_goes_to_review(make_coord, settings, store):
    th = settings.confidence_threshold
    coord = make_coord(MockRetriever([("ds-c", th - 0.05)]))
    resp = coord.search({"q": "enterococci"})
    assert "ds-c" not in [i.package_id for i in resp.results]
    assert [i.package_id for i in resp.review_candidates] == ["ds-c"]
    q = store.pending_reviews()
    assert q[0]["package_id"] == "ds-c" and q[0]["status"] == "pending_review"


def test_tc14_timeout_triggers_fallback(make_coord, settings):
    coord = make_coord(MockRetriever([("ds-b", 0.9)], delay_s=settings.semantic_deadline_s + 0.4))
    resp = coord.search({"q": "enterococci"})
    assert resp.fallback and resp.fallback_reason == "timeout"
    assert resp.latency_ms < (settings.semantic_deadline_s + 0.3) * 1000
    assert any(e.get("error_code") == "timeout" for e in read_log(settings.log_path))


@pytest.mark.slow
def test_incompatible_index_detected(encoder, small_index):
    class OtherEncoder:
        model_id, dimension = "other-model", 300
    with pytest.raises(SemanticError) as e:
        LocalEmbeddingRetriever(OtherEncoder(), small_index)
    assert e.value.code == "incompatible_index"
