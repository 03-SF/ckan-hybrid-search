"""Group D - integration and data. REQ: R5, R12, R13."""

import copy
import json

from hybrid_search.ai.mock_adapter import MockRetriever
from tests.conftest import read_log


def test_tc16_ai_result_stored_with_metadata(make_coord, store, settings):
    low = round(settings.confidence_threshold - 0.05, 2)  # A4: relative to the threshold
    coord = make_coord(MockRetriever([("ds-b", 0.9), ("ds-c", low)], model_version="mock-7"))
    resp = coord.search({"q": "enterococci"})
    ev = [e for e in store.events() if e["request_id"] == resp.request_id][0]
    assert ev["model_version"] == "mock-7" and ev["created_at"] and ev["query_hmac"]
    rq = store.pending_reviews()[0]
    assert rq["request_id"] == resp.request_id and rq["package_id"] == "ds-c"
    assert rq["similarity"] == low and rq["model_version"] == "mock-7" and rq["created_at"]
    entry = [e for e in read_log(settings.log_path) if e.get("request_id") == resp.request_id][0]
    assert entry["output_ids"] == [i.package_id for i in resp.results] and entry["confidence"] == 0.9


def test_tc17_logging_complete_and_safe(make_coord, settings):
    s = settings
    coord = make_coord(MockRetriever([("ds-b", 0.9)]))
    coord.search({"q": "enterococci results for alex@example.org call 0412 345 678"})
    with open(s.log_path) as fh:
        raw = fh.read()
    entry = [e for e in read_log(s.log_path) if e["event"] == "search"][-1]
    for key in ("request_id", "output_ids", "confidence", "latency_ms", "model_version", "query_hmac"):
        assert key in entry
    assert "alex@example.org" not in raw and "0412 345 678" not in raw
    assert "enterococci" not in raw  # raw query never logged
    assert "test-secret" not in raw


def test_tc18_review_decisions_saved_as_feedback(make_coord, store, settings):
    th = settings.confidence_threshold  # A4: relative to the threshold
    coord = make_coord(MockRetriever([("ds-c", th - 0.15), ("ds-f", th - 0.14)]))
    coord.search({"q": "enterococci"})
    a, b = store.pending_reviews()[:2]
    store.decide_review(a["id"], "accepted", "rev-01", 2)
    store.decide_review(b["id"], "corrected", "rev-02", 1, corrected_value="partly relevant: wrong region")
    fb = store.feedback()
    decisions = [(f["decision"], f["reviewer_id"]) for f in fb]
    assert decisions == [("accepted", "rev-01"), ("corrected", "rev-02")]
    assert fb[1]["corrected_value"] == "partly relevant: wrong region" and all(f["created_at"] for f in fb)
    assert store.pending_reviews() == []


def test_tc19_existing_records_unchanged(make_coord, repo, records):
    before = copy.deepcopy(records)
    snapshot = json.dumps(repo.all(), sort_keys=True)
    coord = make_coord(MockRetriever([("ds-a", 0.9), ("ds-b", 0.8)]))
    for q in ("enterococci", "water", "groundwater bore"):
        resp = coord.search({"q": q})
        for it in resp.results:  # mutate the returned objects on purpose
            it.title = "changed"
    assert json.dumps(repo.all(), sort_keys=True) == snapshot
    assert records == before
