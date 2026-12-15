"""Remote embedding provider over HTTP (provider B).

The remote service returns a query vector; similarity is computed against
the local index, so the manifest model_id returned by the service must
match the index. The API key comes from configuration (environment) and
is sent only in the Authorization header; it is never logged.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request

import numpy as np

from hybrid_search.ai.interface import SemanticCandidate, SemanticError, SemanticResult


class HttpEmbeddingRetriever:
    def __init__(self, url: str, api_key: str, index, timeout_s: float = 2.0):
        if not url:
            raise SemanticError("not_configured", "remote URL missing")
        self._url = url.rstrip("/")
        self._key = api_key
        self._index = index
        self._timeout = timeout_s
        self.model_version = f"http:{index.manifest.version}"

    def __repr__(self) -> str:  # never expose the key
        return f"HttpEmbeddingRetriever(url={self._url!r}, api_key='***')"

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self._url + "/health", timeout=self._timeout) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def _post(self, text: str) -> dict:
        body = json.dumps({"text": text}).encode("utf-8")
        req = urllib.request.Request(self._url + "/embed", data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise SemanticError("auth_failed", f"provider returned {exc.code}") from None
            raise SemanticError("provider_error", f"provider returned {exc.code}") from None
        except (socket.timeout, TimeoutError):
            raise SemanticError("timeout", "provider timed out") from None
        except (urllib.error.URLError, OSError) as exc:
            if isinstance(getattr(exc, "reason", None), (socket.timeout, TimeoutError)):
                raise SemanticError("timeout", "provider timed out") from None
            raise SemanticError("unavailable", "provider unreachable") from None
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise SemanticError("malformed_response", "invalid JSON") from None

    def retrieve(self, query: str, depth: int) -> SemanticResult:
        start = time.perf_counter()
        data = self._post(query)
        if not isinstance(data, dict):
            raise SemanticError("malformed_response", "response is not a JSON object")
        if data.get("model_id") != self._index.manifest.model_id:
            raise SemanticError("incompatible_index", "remote model differs from index")
        vec = data.get("vector")
        if not isinstance(vec, list) or len(vec) != self._index.manifest.dimension:
            raise SemanticError("malformed_response", "vector missing or wrong dimension")
        qv = np.asarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(qv)):
            raise SemanticError("malformed_response", "non-finite vector")
        if not np.any(qv):
            raise SemanticError("no_vector", "query has no in-vocabulary terms")
        hits = self._index.top_k(qv, depth)
        cands = tuple(SemanticCandidate(pid, sim) for pid, sim in hits)
        return SemanticResult(cands, max((c.similarity for c in cands), default=0.0),
                              self.model_version, (time.perf_counter() - start) * 1000)
