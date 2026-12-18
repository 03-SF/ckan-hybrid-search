# RAW OUTPUT of the code-generation tool for docs/a4/prompt.md (saved unedited).

import hashlib
from collections import Counter

import numpy as np


class SifVectorEncoder:
    """Smooth Inverse Frequency sentence encoder on top of spaCy word vectors.

    v(s) = sum_w a/(a+p(w)) * v_w / |s|, then remove the projection on the first
    principal component u of the fitted corpus vectors: v = v - (v.u) u.
    """

    def __init__(self, base, a: float = 1e-3):
        self._base = base              # a SpacyVectorEncoder (tokens, vocab, stop words)
        self.a = a
        self.dimension = base.dimension
        self.model_id = base.model_id
        self._p: dict[str, float] = {}
        self._pc = np.zeros(self.dimension, dtype=np.float32)
        self.preprocessing = "sif-unfitted"

    def tokens(self, text: str) -> list[str]:
        return self._base.tokens(text)

    def _weighted(self, text: str) -> np.ndarray:
        vecs, weights = [], []
        for tok in self.tokens(text):
            if tok in self._base._stop:
                continue
            lex = self._base._vocab[tok]
            if not lex.has_vector:
                continue
            p = self._p.get(tok, 0.0)
            weights.append(self.a / (self.a + p))
            vecs.append(lex.vector)
        if not vecs:
            return np.zeros(self.dimension, dtype=np.float32)
        return np.average(np.asarray(vecs, dtype=np.float32), axis=0, weights=weights)

    def fit(self, texts: list[str]) -> "SifVectorEncoder":
        counts = Counter(t for text in texts for t in self.tokens(text))
        total = sum(counts.values())
        self._p = {t: c / total for t, c in counts.items()}
        X = np.vstack([self._weighted(t) for t in texts])
        _, _, vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
        self._pc = vt[0].astype(np.float32)
        h = hashlib.sha256(repr(sorted(self._p.items())).encode() + self._pc.tobytes()).hexdigest()
        self.preprocessing = f"sif-a{self.a}-pc1-{h[:12]}"
        return self

    def encode(self, text: str) -> np.ndarray:
        v = self._weighted(text)
        if not np.any(v):
            return v
        v = v - np.dot(v, self._pc) * self._pc
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v
