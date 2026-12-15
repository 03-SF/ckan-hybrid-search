"""Group B - deterministic business rules. REQ: R1, R4, R5, R11."""

from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.rules.candidate_gate import gate
from hybrid_search.rules.rank_fusion import reciprocal_rank_fusion
from tests.conftest import read_log


def test_tc06_rules_same_output_for_same_input(make_coord, mock_ok):
    coord = make_coord(mock_ok)
    outs = {tuple(i.package_id for i in coord.search({"q": "enterococci water"}).results) for _ in range(10)}
    assert len(outs) == 1
    fused = {tuple(reciprocal_rank_fusion({"a": ["x", "y"], "b": ["y", "z"]}, 60)) for _ in range(10)}
    assert len(fused) == 1


def test_rrf_tie_break_by_id():
    fused = reciprocal_rank_fusion({"a": ["b", "a"], "b": ["a", "b"]}, 60)
    assert [p for p, _ in fused] == ["a", "b"]


def test_gate_drops_private_deleted_missing_and_filtered(repo):
    ids = ["ds-a", "ds-d", "ds-e", "ds-zzz", "ds-c", "ds-a"]
    assert gate(ids, repo, {}) == ["ds-a", "ds-c"]
    assert gate(ids, repo, {"organization": "wro"}) == ["ds-c"]
    assert gate(ids, repo, {}, frozenset({"sea"})) == ["ds-a", "ds-d", "ds-c"]


def test_tc07_ai_output_breaking_business_rule_is_blocked(make_coord, settings, store):
    # (a) eligible-but-private candidate: gate removes it, rest of AI output used
    coord = make_coord(MockRetriever([("ds-d", 0.95), ("ds-b", 0.9)]))
    resp = coord.search({"q": "enterococci"})
    assert "ds-d" not in [i.package_id for i in resp.results]
    # (b) candidate that does not exist: whole AI output rejected, fallback, logged
    coord = make_coord(MockRetriever([("ds-ghost", 0.95)]))
    resp = coord.search({"q": "enterococci"})
    assert resp.fallback and resp.fallback_reason == "rejected:unknown_dataset_id"
    assert any(e.get("error_code") == "rejected:unknown_dataset_id" for e in read_log(settings.log_path))
    assert any(r["kind"] == "ai_output_incident" for r in store.pending_reviews())


def test_tc08_core_workflow_runs_with_ai_flag_off(make_coord, settings):
    from dataclasses import replace

    mock = MockRetriever([("ds-a", 0.9)])
    coord = make_coord(mock, replace(settings, ai_enabled=False))
    resp = coord.search({"q": "enterococci", "mode": "hybrid"})
    assert resp.mode_used == "conventional" and mock.calls == []
    assert [i.package_id for i in resp.results] == ["ds-a"]
    assert all(i.origin == "keyword" for i in resp.results)
