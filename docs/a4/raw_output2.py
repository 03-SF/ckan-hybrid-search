# RAW OUTPUT of the code-generation tool for docs/a4/prompt2.md (saved unedited).

import math
import time

import numpy as np

from hybrid_search.ai.interface import SemanticCandidate, SemanticError, SemanticResult


class CalibratedEmbeddingRetriever:
    """Per-query calibrated semantic retrieval.

    For a query q, s_i = cos(q, d_i) for every indexed record. The returned score is
    tanh(z_i / scale) with z_i = (s_i - mean(s)) / std(s): a record must stand out from
    the query's own similarity distribution to score high. tanh is monotonic and maps
    z into (-1, 1); scale (default 4.0) controls how fast scores saturate.
    """

    def __init__(self, encoder, index, scale: float = 4.0):
        if encoder.model_id != index.manifest.model_id or encoder.dimension != index.manifest.dimension:
            raise SemanticError("incompatible_index", "encoder and index manifest differ")
        self._encoder = encoder
        self._index = index
        self.scale = scale
        self.model_version = f"{index.manifest.version}|zcal-tanh{scale:g}"

    def health(self) -> bool:
        return len(self._index.ids) > 0

    def retrieve(self, query: str, depth: int) -> SemanticResult:
        start = time.perf_counter()
        qv = self._encoder.encode(query)
        if not np.any(qv):
            raise SemanticError("no_vector", "query has no in-vocabulary terms")
        sims = self._index.matrix @ qv.astype(np.float32)
        mu = float(sims.mean())
        sd = float(sims.std())
        if sd == 0:
            z = np.zeros_like(sims)
        else:
            z = (sims - mu) / sd
        scores = np.tanh(z / self.scale)
        ids = np.array(self._index.ids)
        order = np.lexsort((ids, -scores))[:depth]
        cands = tuple(SemanticCandidate(self._index.ids[i], float(scores[i])) for i in order)
        extra = {"raw_cosine": {self._index.ids[i]: float(sims[i]) for i in order},
                 "z": {self._index.ids[i]: float(z[i]) for i in order},
                 "query_mean": mu, "query_std": sd}
        return SemanticResult(cands, max((c.similarity for c in cands), default=0.0),
                              self.model_version, (time.perf_counter() - start) * 1000, extra)
