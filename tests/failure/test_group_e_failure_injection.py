"""Group E - failure injection: faults are caused on purpose. REQ: R2, R6, R9, R11, R15."""

import socket
import threading
from dataclasses import replace

import pytest
from scripts.fake_embedding_server import serve

from hybrid_search.ai.embedding import VectorIndex
from hybrid_search.ai.factory import build_retriever
from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.bootstrap import embedding_texts
from tests.conftest import read_log


def _free_closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here any more
    return port


@pytest.fixture
def small_index(encoder, repo):
    return VectorIndex.build(embedding_texts(repo), encoder)


@pytest.mark.slow
def test_tc20_model_api_unavailable(small_index, settings, make_coord):
    s = replace(
        settings, provider="http", remote_url=f"http://127.0.0.1:{_free_closed_port()}", remote_api_key="k"
    )
    coord = make_coord(build_retriever(s, small_index), s)
    resp = coord.search({"q": "enterococci"})
    assert resp.fallback and resp.fallback_reason == "unavailable"
    assert resp.notice and [i.package_id for i in resp.results] == ["ds-a"]
    assert coord.search({"q": "groundwater"}).results  # system stays usable
    assert any(e.get("error_code") == "unavailable" for e in read_log(s.log_path))


@pytest.mark.slow
def test_tc21_latency_exceeds_limit(encoder, small_index, settings, make_coord):
    srv = serve(encoder, "k", 0, delay_s=settings.semantic_deadline_s + 0.5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = replace(
            settings,
            provider="http",
            remote_url=f"http://127.0.0.1:{srv.server_address[1]}",
            remote_api_key="k",
        )
        resp = make_coord(build_retriever(s, small_index), s).search({"q": "enterococci"})
    finally:
        srv.shutdown()
        srv.server_close()
    assert resp.fallback and resp.fallback_reason == "timeout"
    assert resp.latency_ms < (settings.semantic_deadline_s + 0.4) * 1000
    assert any(e.get("error_code") == "timeout" for e in read_log(settings.log_path))


@pytest.mark.parametrize(
    "partial",
    [
        {"mode": "hybrid"},
        {"q": None, "mode": "hybrid"},
        {"q": "x", "mode": "hybrid", "filters": {"bogus": "1"}},
        [],
    ],
)
def test_tc22_partial_input_bypassing_form_rejected(make_coord, partial):
    from hybrid_search.rules.query_validator import ValidationError

    mock = MockRetriever([("ds-a", 0.9)])
    with pytest.raises(ValidationError):
        make_coord(mock).search(partial)
    assert mock.calls == []


@pytest.mark.parametrize(
    "cands,code",
    [
        ([("ds-a", 7.5)], "rejected:similarity_out_of_range"),
        ([("ds-a", 0.9), ("ds-a", 0.8)], "rejected:duplicate_dataset_id"),
        ([("not-a-dataset", 0.9)], "rejected:unknown_dataset_id"),
    ],
)
def test_tc23_output_violates_business_rule(make_coord, store, cands, code):
    resp = make_coord(MockRetriever(cands)).search({"q": "enterococci"})
    assert resp.fallback and resp.fallback_reason == code
    assert all(i.origin == "keyword" for i in resp.results)
    assert any(r["kind"] == "ai_output_incident" for r in store.pending_reviews())


def test_tc23_wrong_model_version_blocked(make_coord):
    mock = MockRetriever([("ds-a", 0.9)])
    from hybrid_search.ai.interface import SemanticCandidate, SemanticResult

    mock.raw_override = SemanticResult((SemanticCandidate("ds-a", 0.9),), 0.9, "other-model", 1.0)
    resp = make_coord(mock).search({"q": "enterococci"})
    assert resp.fallback_reason == "rejected:model_version_mismatch"


def test_tc24_sensitive_data_masked_before_ai_call(make_coord, settings):
    mock = MockRetriever([("ds-a", 0.9)])
    make_coord(mock).search({"q": "water data from jo.smith@agency.vic.gov.au phone +61 3 9999 1234"})
    sent = mock.calls[0]
    assert "jo.smith@agency.vic.gov.au" not in sent and "[EMAIL]" in sent
    assert "9999 1234" not in sent and "[PHONE]" in sent
    entry = [e for e in read_log(settings.log_path) if e["event"] == "search"][-1]
    assert entry["pii_masked"] is True


@pytest.mark.slow
def test_tc24_maintainer_contact_never_embedded(full_repo):
    texts = embedding_texts(full_repo)
    emails = {r["maintainer_email"] for r in full_repo.all()}
    assert not any(e in t for t in texts.values() for e in emails)


@pytest.mark.slow
def test_tc25_invalid_api_credentials(encoder, small_index, settings, make_coord):
    srv = serve(encoder, "correct-key-123", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = replace(
            settings,
            provider="http",
            remote_url=f"http://127.0.0.1:{srv.server_address[1]}",
            remote_api_key="WRONG-KEY-SHOULD-NOT-APPEAR",
        )
        retr = build_retriever(s, small_index)
        resp = make_coord(retr, s).search({"q": "enterococci"})
    finally:
        srv.shutdown()
        srv.server_close()
    assert resp.fallback and resp.fallback_reason == "auth_failed"
    with open(s.log_path) as fh:
        assert "WRONG-KEY" not in fh.read()
    assert "WRONG-KEY" not in repr(retr) and "WRONG-KEY" not in repr(s)
