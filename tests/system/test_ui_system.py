"""System tests through the Flask UI. TC-15 (Group D) and Group H. REQ: R13, R14, R15."""

import pytest

from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.web.app import create_app


@pytest.fixture
def client_for(make_coord):
    def _c(retriever):
        app = create_app(make_coord(retriever))
        app.testing = True
        return app.test_client()

    return _c


def test_tc15_complete_operation_through_ui(client_for, store):
    c = client_for(MockRetriever([("ds-b", 0.9), ("ds-c", 0.8)]))
    r = c.get("/search", query_string={"q": "enterococci", "mode": "hybrid"})
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert "AI semantic match" in html or "AI + keyword match" in html
    assert "mode used: hybrid" in html and store.events()


def test_tc35_ai_and_rule_results_labelled(client_for):
    c = client_for(MockRetriever([("ds-c", 0.9)]))
    html = c.get("/search", query_string={"q": "enterococci"}).get_data(as_text=True)
    assert "Keyword match (rule-based)" in html  # ds-a from keyword path
    assert "AI semantic match (check relevance)" in html  # ds-c from AI only
    assert "not a probability" in html


def test_tc36_fallback_state_shown(client_for):
    c = client_for(MockRetriever(error="unavailable"))
    r = c.get("/search", query_string={"q": "enterococci"})
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert "Related-meaning search is unavailable" in html and "Recreational water" in html


def test_tc37_accept_edit_reject_regenerate(client_for, store):
    c = client_for(MockRetriever([("ds-c", 0.30), ("ds-f", 0.31), ("ds-b", 0.32)]))
    first = c.get("/search", query_string={"q": "enterococci"}).get_data(as_text=True)
    ids = [r["id"] for r in store.pending_reviews()]
    hdr = {"X-Demo-Role": "reviewer", "X-Demo-User": "rev-09"}
    for rid, decision in zip(ids, ["accepted", "corrected", "rejected"], strict=True):
        assert (
            c.post(
                f"/review/{rid}", data={"decision": decision, "corrected_value": "note"}, headers=hdr
            ).status_code
            == 302
        )
    fb = store.feedback()
    assert [f["decision"] for f in fb] == ["accepted", "corrected", "rejected"]
    form = {"request_id": "r", "package_id": "ds-a", "judgment": "2"}
    assert c.post("/feedback", data=form).status_code == 200
    again = c.get("/search", query_string={"q": "enterococci"}).get_data(as_text=True)  # regenerate
    strip = lambda h: [line for line in h.splitlines() if "request_id" not in line]  # noqa: E731
    assert strip(first) == strip(again)


def test_invalid_input_shows_message(client_for):
    c = client_for(MockRetriever())
    r = c.get("/search", query_string={"q": "<script>x</script>"})
    assert r.status_code == 400 and "Please correct the search" in r.get_data(as_text=True)


def test_total_outage_shows_unavailable(make_coord):
    coord = make_coord(MockRetriever(error="unavailable"))

    class Broken:
        def search(self, *a, **k):
            raise ConnectionError("solr down")

    coord.lexical = Broken()
    app = create_app(coord)
    r = app.test_client().get("/search", query_string={"q": "enterococci"})
    assert r.status_code == 503 and "Search is unavailable" in r.get_data(as_text=True)
