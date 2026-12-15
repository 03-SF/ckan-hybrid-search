"""Hybrid search coordinator: validation, retrieval, gating, fusion, fallback."""

from __future__ import annotations

import concurrent.futures as cf
import time
import uuid
from dataclasses import dataclass, field

from hybrid_search.ai.interface import SemanticError
from hybrid_search.logging_setup import query_hmac
from hybrid_search.rules import candidate_gate, review_policy
from hybrid_search.rules.output_validator import AIOutputRejected, validate_semantic_output
from hybrid_search.rules.privacy import mask_pii
from hybrid_search.rules.query_validator import validate_request
from hybrid_search.rules.rank_fusion import reciprocal_rank_fusion


class SearchUnavailable(RuntimeError):
    """Both the keyword path and (if used) the semantic path failed."""


@dataclass
class ResultItem:
    package_id: str
    title: str
    organization: str
    origin: str            # both | keyword | semantic
    label: str             # text shown to the user
    similarity: float | None = None


@dataclass
class SearchResponse:
    request_id: str
    mode_used: str
    results: list[ResultItem]
    review_candidates: list[ResultItem] = field(default_factory=list)
    fallback: bool = False
    fallback_reason: str | None = None
    notice: str | None = None
    model_version: str | None = None
    confidence: float | None = None
    latency_ms: float = 0.0
    total: int = 0


ORIGIN_LABEL = {"both": "AI + keyword match", "semantic": "AI semantic match (check relevance)",
                "keyword": "Keyword match (rule-based)"}


class HybridSearchCoordinator:
    def __init__(self, settings, repository, lexical, retriever=None, store=None, logger=None):
        self.s = settings
        self.repo = repository
        self.lexical = lexical
        self.retriever = retriever
        self.store = store
        self.log = logger
        self._known = repository.ids()
        self._pool = cf.ThreadPoolExecutor(max_workers=8, thread_name_prefix="semantic")

    def search(self, raw: dict, user_orgs: frozenset = frozenset()) -> SearchResponse:
        start = time.perf_counter()
        rid = str(uuid.uuid4())
        vq = validate_request(raw, self.s.max_query_chars)
        depth = self.s.candidate_depth
        use_ai = vq.mode == "hybrid" and self.s.ai_enabled and self.retriever is not None
        fallback, reason, sem, notice, masked = False, None, None, None, False
        future = None
        if use_ai:
            ai_query, masked = mask_pii(vq.text)
            future = self._pool.submit(self.retriever.retrieve, ai_query, depth)
        try:
            lex = self.lexical.search(vq.text, depth) if vq.text else \
                [(pid, 0.0) for pid in sorted(self._known)][:depth]
        except Exception as exc:  # keyword path is mandatory
            self._log("search_unavailable", rid, error=type(exc).__name__)
            raise SearchUnavailable("keyword search failed") from exc
        if future is not None:
            try:
                sem = future.result(timeout=self.s.semantic_deadline_s)
                validate_semantic_output(sem, self._known, self.retriever.model_version, depth)
            except cf.TimeoutError:
                future.cancel()
                fallback, reason, sem = True, "timeout", None
            except SemanticError as exc:
                fallback, reason, sem = True, exc.code, None
            except AIOutputRejected as exc:
                fallback, reason, sem = True, f"rejected:{exc.code}", None
            except Exception as exc:  # unexpected provider bug must not reach the user
                fallback, reason, sem = True, f"provider_exception:{type(exc).__name__}", None
        lex_ids = candidate_gate.gate([p for p, _ in lex], self.repo, vq.filters, user_orgs)
        review, accepted_sem = [], []
        if sem is not None:
            sem_ids = candidate_gate.gate([c.package_id for c in sem.candidates], self.repo, vq.filters, user_orgs)
            sims = {c.package_id: c.similarity for c in sem.candidates}
            lex_set = set(lex_ids)
            for pid in sem_ids:
                if review_policy.classify(sims[pid], pid in lex_set, self.s.confidence_threshold) == \
                        review_policy.AUTO:
                    accepted_sem.append(pid)
                else:
                    review.append(pid)
            fused = reciprocal_rank_fusion({"keyword": lex_ids, "semantic": accepted_sem}, self.s.rrf_k)
            ordered = [p for p, _ in fused]
        else:
            sims = {}
            ordered = lex_ids
        if fallback and reason == "no_vector":
            notice = ("Related-meaning matching was not used because the query has no recognised words; "
                      "showing keyword results.")
        elif fallback:
            notice = "Related-meaning search is unavailable; showing standard keyword results."
        elif use_ai and not ordered:
            notice = "No eligible datasets found. Try broader words or remove filters."
        page = ordered[(vq.page - 1) * self.s.page_size: vq.page * self.s.page_size]
        lex_set, sem_set = set(lex_ids), set(accepted_sem)
        items = []
        for pid in page:
            rec = self.repo.get(pid)
            origin = "both" if pid in lex_set and pid in sem_set else ("semantic" if pid in sem_set else "keyword")
            items.append(ResultItem(pid, rec["title"], rec["organization_title"], origin,
                                    ORIGIN_LABEL[origin], sims.get(pid)))
        review_items = []
        for pid in review[:5]:
            rec = self.repo.get(pid)
            review_items.append(ResultItem(pid, rec["title"], rec["organization_title"], "semantic",
                                           "Unverified AI suggestion - pending review", sims.get(pid)))
        latency = (time.perf_counter() - start) * 1000
        mv = self.retriever.model_version if use_ai else None
        conf = sem.confidence if sem is not None else None
        resp = SearchResponse(rid, "hybrid" if (use_ai and not fallback) else "conventional", items,
                              review_items, fallback, reason, notice, mv, conf, latency, len(ordered))
        if self.store is not None:
            qh = query_hmac(self.s.hmac_secret, vq.text)
            self.store.record_event(rid, mv, qh, vq.mode, fallback, latency, reason)
            for it in review_items:
                self.store.enqueue_review(rid, it.package_id, "low_confidence", it.similarity, mv)
            if reason and reason.startswith("rejected:"):
                self.store.enqueue_review(rid, None, "ai_output_incident", None, mv)
        self._log("search", rid, mode=vq.mode, mode_used=resp.mode_used, model_version=mv,
                  query_hmac=query_hmac(self.s.hmac_secret, vq.text), pii_masked=masked,
                  output_ids=[i.package_id for i in items], review_ids=[i.package_id for i in review_items],
                  confidence=conf, latency_ms=round(latency, 2),
                  ai_latency_ms=round(sem.latency_ms, 2) if sem is not None else None,
                  fallback=fallback, error_code=reason, total=len(ordered))
        return resp

    def _log(self, event: str, rid: str, **fields) -> None:
        if self.log is not None:
            self.log.info(event, extra={"fields": {"request_id": rid, **fields}})
