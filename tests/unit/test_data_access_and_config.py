"""Unit tests for keyword search (CKAN defaults), config and repository. REQ: R1, R15."""

import pytest

from hybrid_search.config.settings import Settings, load_dotenv
from hybrid_search.data_access.lexical_search import BM25Index, load_synonyms, min_should_match


@pytest.mark.parametrize("n,need", [(1, 1), (2, 2), (3, 2), (5, 4), (6, 4), (10, 8)])
def test_ckan_minimum_should_match(n, need):
    assert min_should_match(n) == need  # mm = "2<-1 5<80%"


def test_bm25_stemming_title_boost_and_mm(records):
    idx = BM25Index(records)
    hits = [p for p, _ in idx.search("enterococci samples")]  # 'samples' stems to 'sampl'
    assert hits[0] == "ds-a"
    assert idx.search("enterococci mars rover") == []  # 2 of 3 clauses < mm
    assert idx.search("") == []


def test_synonym_expansion_matches_like_solr_synonym_filter(records):
    idx = BM25Index(records)
    assert idx.search("swimming germs") == []
    syn = load_synonyms({"_note": "x", "germs": ["microbial"], "swimming": ["bathing"]})
    assert "_note" not in syn
    assert [p for p, _ in idx.search("swimming germs", synonyms=syn)] == ["ds-b"]


def test_identifier_query_matches_name_field(records):
    idx = BM25Index(records)
    assert idx.search("ds-c")[0][0] == "ds-c"


def test_settings_from_env_and_secret_not_in_repr(tmp_path, monkeypatch):
    s = Settings.from_env(
        {
            "HYBRID_AI_ENABLED": "false",
            "HYBRID_PROVIDER": "http",
            "HYBRID_REMOTE_API_KEY": "abc123SECRET",
            "HYBRID_RRF_K": "30",
        }
    )
    assert not s.ai_enabled and s.provider == "http" and s.rrf_k == 30
    assert "abc123SECRET" not in repr(s)
    env = tmp_path / ".env"
    env.write_text("# comment\nHYBRID_TEST_ONLY=1\nbadline\n")
    monkeypatch.delenv("HYBRID_TEST_ONLY", raising=False)
    load_dotenv(env)
    import os

    assert os.environ["HYBRID_TEST_ONLY"] == "1"
    load_dotenv(tmp_path / "missing.env")  # no error


def test_repository_returns_copies(repo):
    r = repo.get("ds-a")
    r["title"] = "x"
    assert repo.get("ds-a")["title"] != "x" and repo.get("nope") is None and len(repo) == 6
