"""Group F - AI-specific behaviour with the REAL pretrained model.
Acceptance criteria were fixed before running. Measurements are written to
reports/ai_tests/ for the report. REQ: R6, R10, R11, R14."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.data_access.repository import CatalogueRepository

OUT = Path(__file__).resolve().parents[2] / "reports" / "ai_tests"
pytestmark = pytest.mark.slow


def _save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1))


def _ids(resp):
    return [i.package_id for i in resp.results]


def test_tc26_consistency_across_repeated_runs(real_coord):
    queries = ["is it safe to swim at the beach", "salty soil on farms", "hottest suburbs on summer days"]
    record = {}
    for q in queries:
        runs = [tuple(_ids(real_coord.search({"q": q}))) for _ in range(10)]
        record[q] = {"runs": 10, "distinct_outputs": len(set(runs))}
        assert len(set(runs)) == 1  # allowed variation: none
    _save("tc26_consistency", record)


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def test_tc27_sensitivity_to_small_changes(real_coord):
    base = "germs in sea water"
    variants = {
        "case": "GERMS in Sea Water",
        "spacing": "germs   in sea  water",
        "order": "sea water germs in",
        "typo": "germz in sea water",
        "plural": "germ in sea waters",
    }
    b = _ids(real_coord.search({"q": base}))
    record = {"base": base, "base_top10": b}
    for name, v in variants.items():
        ids = _ids(real_coord.search({"q": v}))
        record[name] = {"query": v, "jaccard_top10": round(_jaccard(b, ids), 3), "top10": ids}
    _save("tc27_sensitivity", record)
    assert record["case"]["jaccard_top10"] == 1.0
    assert record["spacing"]["jaccard_top10"] == 1.0
    assert record["typo"]["jaccard_top10"] >= 0.5
    assert record["plural"]["jaccard_top10"] >= 0.5


def test_tc28_boundary_and_rare_inputs(real_coord):
    cases = {
        "one_char": "a",
        "long_500": ("water quality monitoring " * 25)[:500],
        "rare_concept": "hay fever season pollen levels",
        "unusual": "h2o nasties @ the seaside??",
        "non_english": "qualite de l'eau de baignade",
    }
    record = {}
    for name, q in cases.items():
        resp = real_coord.search({"q": q})
        record[name] = {
            "mode_used": resp.mode_used,
            "fallback_reason": resp.fallback_reason,
            "n_results": len(resp.results),
            "n_review": len(resp.review_candidates),
            "confidence": resp.confidence,
        }
    _save("tc28_boundary", record)
    assert all(isinstance(v["n_results"], int) for v in record.values())  # no crash


def test_tc29_confidence_exactly_at_threshold(make_coord, settings):
    th = settings.confidence_threshold
    outcomes = set()
    for _ in range(5):
        resp = make_coord(MockRetriever([("ds-c", th)])).search({"q": "enterococci"})
        outcomes.add(("ds-c" in _ids(resp), len(resp.review_candidates)))
    assert outcomes == {(True, 0)}  # documented rule: similarity >= threshold is accepted


def test_tc30_not_enough_data(real_coord, make_coord, settings, store):
    resp = real_coord.search({"q": "zzqx vvbn"})  # no in-vocabulary words
    assert resp.mode_used == "conventional" and resp.fallback_reason == "no_vector"
    assert resp.notice and "unavailable" not in resp.notice.lower()
    empty = CatalogueRepository([])
    coord = make_coord(MockRetriever([]), replace(settings), empty)
    r2 = coord.search({"q": "water"})
    assert r2.results == [] and r2.notice and "No eligible datasets" in r2.notice
    _save("tc30_no_data", {"oov_notice": resp.notice, "empty_notice": r2.notice})
