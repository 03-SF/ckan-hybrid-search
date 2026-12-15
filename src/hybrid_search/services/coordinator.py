"""Hybrid search coordinator: validation, retrieval, gating, fusion, fallback."""

from __future__ import annotations

import concurrent.futures as cf
import time
import uuid
from dataclasses import dataclass, field

from hybrid_search.ai.interface import SemanticError
from hybrid_search.logging_setup import query_hmac
from hybrid_search.rules import candidate_gate, review_policy
from hybrid_search.rules.output_validator import AIOutputRejectedError, validate_semantic_output
from hybrid_search.rules.privacy import mask_pii
from hybrid_search.rules.query_validator import validate_request
from hybrid_search.rules.rank_fusion import reciprocal_rank_fusion


class SearchUnavailableError(RuntimeError):
    """Both the keyword path and (if used) the semantic path failed."""


@dataclass
class ResultItem:
    package_id: str
    title: str
    organization: str
    origin: str  # both | keyword | semantic
    label: str  # text shown to the user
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


ORIGIN_LABEL = {
    "both": "AI + keyword match",
    "semantic": "AI semantic match (check relevance)",
    "keyword": "Keyword match (rule-based)",
}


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
        """Validate -> retrieve (keyword + semantic) -> gate -> fuse -> respond."""
        start = time.perf_counter()
        rid = str(uuid.uuid4())
        vq = validate_request(raw, self.s.max_query_chars)
        use_ai = vq.mode == "hybrid" and self.s.ai_enabled and self.retriever is not None
        masked, future = False, None
        if use_ai:
            ai_query, masked = mask_pii(vq.text)
            future = self._pool.submit(self.retriever.retrieve, ai_query, self.s.candidate_depth)
        lex_ids = candidate_gate.gate(self._keyword_ids(vq, rid), self.repo, vq.filters, user_orgs)
        sem, reason = self._await_semantic(future)
        sims, accepted, review = self._split_semantic(sem, lex_ids, vq.filters, user_orgs)
        ordered = self._fuse(lex_ids, accepted) if sem is not None else lex_ids
        page = ordered[(vq.page - 1) * self.s.page_size : vq.page * self.s.page_size]
        resp = SearchResponse(
            request_id=rid,
            mode_used="hybrid" if (use_ai and reason is None) else "conventional",
            results=[self._item(pid, lex_ids, accepted, sims) for pid in page],
            review_candidates=[self._review_item(pid, sims) for pid in review[:5]],
            fallback=reason is not None,
            fallback_reason=reason,
            notice=self._notice(reason, use_ai, ordered),
            model_version=self.retriever.model_version if use_ai else None,
            confidence=sem.confidence if sem is not None else None,
            latency_ms=(time.perf_counter() - start) * 1000,
            total=len(ordered),
        )
        self._persist(resp, vq, sem, masked)
        return resp

    # -- retrieval --------------------------------------------------------
    def _keyword_ids(self, vq, rid: str) -> list[str]:
        if not vq.text:  # conventional browse with empty query
            return sorted(self._known)[: self.s.candidate_depth]
        try:
            return [pid for pid, _ in self.lexical.search(vq.text, self.s.candidate_depth)]
        except Exception as exc:  # keyword path is mandatory
            self._log("search_unavailable", rid, error=type(exc).__name__)
            raise SearchUnavailableError("keyword search failed") from exc

    def _await_semantic(self, future):
        """Return (result, None) or (None, fallback_reason). Never raises."""
        if future is None:
            return None, None
        try:
            sem = future.result(timeout=self.s.semantic_deadline_s)
            validate_semantic_output(sem, self._known, self.retriever.model_version, self.s.candidate_depth)
            return sem, None
        except cf.TimeoutError:
            future.cancel()
            return None, "timeout"
        except SemanticError as exc:
            return None, exc.code
        except AIOutputRejectedError as exc:
            return None, f"rejected:{exc.code}"
        except Exception as exc:  # unexpected provider bug must not reach the user
            return None, f"provider_exception:{type(exc).__name__}"

    def _split_semantic(self, sem, lex_ids, filters, user_orgs):
        """Gate semantic candidates and apply the confidence rule (R7)."""
        if sem is None:
            return {}, [], []
        sims = {c.package_id: c.similarity for c in sem.candidates}
        sem_ids = candidate_gate.gate(list(sims), self.repo, filters, user_orgs)
        lex_set = set(lex_ids)
        accepted, review = [], []
        for pid in sem_ids:
            decision = review_policy.classify(sims[pid], pid in lex_set, self.s.confidence_threshold)
            (accepted if decision == review_policy.AUTO else review).append(pid)
        return sims, accepted, review

    def _fuse(self, lex_ids, accepted) -> list[str]:
        fused = reciprocal_rank_fusion({"keyword": lex_ids, "semantic": accepted}, self.s.rrf_k)
        return [pid for pid, _ in fused]

    # -- presentation -----------------------------------------------------
    def _item(self, pid, lex_ids, accepted, sims) -> ResultItem:
        in_lex, in_sem = pid in lex_ids, pid in accepted
        origin = "both" if in_lex and in_sem else ("semantic" if in_sem else "keyword")
        rec = self.repo.get(pid)
        return ResultItem(
            pid, rec["title"], rec["organization_title"], origin, ORIGIN_LABEL[origin], sims.get(pid)
        )

    def _review_item(self, pid, sims) -> ResultItem:
        rec = self.repo.get(pid)
        return ResultItem(
            pid,
            rec["title"],
            rec["organization_title"],
            "semantic",
            "Unverified AI suggestion - pending review",
            sims.get(pid),
        )

    @staticmethod
    def _notice(reason, use_ai, ordered) -> str | None:
        if reason == "no_vector":
            return (
                "Related-meaning matching was not used because the query has no recognised words; "
                "showing keyword results."
            )
        if reason is not None:
            return "Related-meaning search is unavailable; showing standard keyword results."
        if use_ai and not ordered:
            return "No eligible datasets found. Try broader words or remove filters."
        return None

    # -- persistence and logging -----------------------------------------
    def _persist(self, resp: SearchResponse, vq, sem, masked: bool) -> None:
        qh = query_hmac(self.s.hmac_secret, vq.text)
        if self.store is not None:
            self.store.record_event(
                resp.request_id,
                resp.model_version,
                qh,
                vq.mode,
                resp.fallback,
                resp.latency_ms,
                resp.fallback_reason,
            )
            for it in resp.review_candidates:
                self.store.enqueue_review(
                    resp.request_id, it.package_id, "low_confidence", it.similarity, resp.model_version
                )
            if resp.fallback_reason and resp.fallback_reason.startswith("rejected:"):
                self.store.enqueue_review(
                    resp.request_id, None, "ai_output_incident", None, resp.model_version
                )
        self._log(
            "search",
            resp.request_id,
            mode=vq.mode,
            mode_used=resp.mode_used,
            model_version=resp.model_version,
            query_hmac=qh,
            pii_masked=masked,
            output_ids=[i.package_id for i in resp.results],
            review_ids=[i.package_id for i in resp.review_candidates],
            confidence=resp.confidence,
            latency_ms=round(resp.latency_ms, 2),
            ai_latency_ms=round(sem.latency_ms, 2) if sem is not None else None,
            fallback=resp.fallback,
            error_code=resp.fallback_reason,
            total=resp.total,
        )

    def _log(self, event: str, rid: str, **fields) -> None:
        if self.log is not None:
            self.log.info(event, extra={"fields": {"request_id": rid, **fields}})
