"""Conventional keyword search modelled on CKAN 2.12.1 defaults.

CKAN sends package_search to Solr with (ckan/lib/search/query.py):
  defType=dismax, qf="name^4 title^4 tags^2 groups^2 text",
  mm="2<-1 5<80%", q.op=AND
and its schema analyses text with a word-delimiter filter, lower-casing and
the Snowball English stemmer (ckan/config/solr/schema.xml). This module
re-implements that behaviour in Python with per-field Okapi BM25
(k1=1.2, b=0.75, the Lucene defaults). It is a faithful simulation, not
Solr itself: phrase handling, ASCII folding and Solr's exact BM25 length
encoding are simplified. Query-time synonyms mirror Solr's
SynonymGraphFilter (expand=true) and give the non-AI synonym baseline.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from nltk.stem.snowball import SnowballStemmer

_STEM = SnowballStemmer("english")
_SPLIT = re.compile(r"[^a-z0-9]+")
FIELD_BOOSTS = {"name": 4.0, "title": 4.0, "tags": 2.0, "groups": 2.0, "text": 1.0}


def analyze(term: str) -> list[str]:
    """Word-delimiter split + lower-case + Snowball stem (one whitespace term)."""
    return [_STEM.stem(p) for p in _SPLIT.split(term.lower()) if p]


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for term in text.split():
        out.extend(analyze(term))
    return out


def min_should_match(n_clauses: int) -> int:
    """CKAN default mm '2<-1 5<80%'."""
    if n_clauses <= 2:
        return n_clauses
    if n_clauses <= 5:
        return n_clauses - 1
    return math.floor(n_clauses * 0.8)


def _fields(record: dict) -> dict[str, str]:
    res = " ".join(f"{r.get('name', '')} {r.get('description', '')}" for r in record.get("resources", []))
    tags = " ".join(record.get("tags", []))
    text = " ".join(
        [
            record.get("name", ""),
            record.get("title", ""),
            record.get("notes", ""),
            tags,
            record.get("organization_title", ""),
            res,
            record.get("maintainer", ""),
        ]
    )
    return {
        "name": record.get("name", ""),
        "title": record.get("title", ""),
        "tags": tags,
        "groups": record.get("organization_title", ""),
        "text": text,
    }


class _FieldStats:
    def __init__(self, docs: list[list[str]]):
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = (sum(self.len) / len(self.len)) or 1.0 if self.len else 1.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}


class BM25Index:
    def __init__(self, records: list[dict], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = [r["id"] for r in records]
        per_field = {f: [] for f in FIELD_BOOSTS}
        for r in records:
            for f, value in _fields(r).items():
                per_field[f].append(tokenize(value))
        self.stats = {f: _FieldStats(docs) for f, docs in per_field.items()}

    def _bm25(self, field: str, i: int, tokens: list[str]) -> float:
        st = self.stats[field]
        s = 0.0
        for t in tokens:
            f = st.tf[i].get(t)
            if not f:
                return 0.0  # all sub-tokens of a clause must match
            denom = f + self.k1 * (1 - self.b + self.b * st.len[i] / st.avgdl)
            s += st.idf[t] * f * (self.k1 + 1) / denom
        return s

    def _clause_score(self, i: int, alternatives: list[list[str]]) -> float:
        best = 0.0
        for alt in alternatives:
            for field, boost in FIELD_BOOSTS.items():
                best = max(best, boost * self._bm25(field, i, alt))
        return best

    def search(
        self, query: str, depth: int = 50, synonyms: dict[str, list[str]] | None = None
    ) -> list[tuple[str, float]]:
        clauses = []
        for term in query.split():
            base = analyze(term)
            if not base:
                continue
            alts = [base]
            for syn in (synonyms or {}).get(term.lower(), []):
                a = analyze(syn)
                if a:
                    alts.append(a)
            clauses.append(alts)
        if not clauses:
            return []
        need = min_should_match(len(clauses))
        scores = []
        for i in range(len(self.ids)):
            per_clause = [self._clause_score(i, alts) for alts in clauses]
            matched = sum(1 for s in per_clause if s > 0)
            if matched >= need and matched > 0:
                scores.append((self.ids[i], sum(per_clause)))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:depth]


def load_synonyms(mapping: dict) -> dict[str, list[str]]:
    """Drop documentation keys (those starting with '_')."""
    return {k.lower(): list(v) for k, v in mapping.items() if not k.startswith("_")}
