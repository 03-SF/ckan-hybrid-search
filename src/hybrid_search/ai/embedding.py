"""Pretrained word-vector encoder and a versioned in-memory vector index.

Model: spaCy en_core_web_md 3.8.0 (300-d pretrained word vectors).
A text vector is the mean of in-vocabulary, non-stop-word token vectors,
L2-normalised. The manifest pins model, preprocessing and corpus hash so
that query vectors are never compared with an incompatible index (R3).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

PREPROCESSING_VERSION = "lower-alnum-stopfree-pluralfold-meanpool-v2"
_TOKEN = re.compile(r"[a-z0-9][a-z0-9.\-]*")


class SpacyVectorEncoder:
    """Encodes text with pretrained spaCy vectors (local inference)."""

    def __init__(self, model_name: str = "en_core_web_md"):
        import spacy  # imported lazily so tests with mocks do not need it

        nlp = spacy.load(
            model_name,
            exclude=["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner", "senter"],
        )
        self._vocab = nlp.vocab
        self._stop = nlp.Defaults.stop_words
        meta = nlp.meta
        self.dimension = int(self._vocab.vectors.shape[1])
        self.model_id = f"{meta['lang']}_{meta['name']}-{meta['version']}"

    def tokens(self, text: str) -> list[str]:
        return [self._fold(t.strip(".-")) for t in _TOKEN.findall(text.lower()) if t.strip(".-")]

    def _fold(self, tok: str) -> str:
        """Map simple plurals to an in-vocabulary singular (fix for defect D-03)."""
        if len(tok) > 3 and tok.endswith("ies") and self._has(tok[:-3] + "y"):
            return tok[:-3] + "y"
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and self._has(tok[:-1]):
            return tok[:-1]
        return tok

    def _has(self, tok: str) -> bool:
        return self._vocab.has_vector(tok)

    def encode(self, text: str) -> np.ndarray:
        vecs = []
        for tok in self.tokens(text):
            if tok in self._stop:
                continue
            lex = self._vocab[tok]
            if lex.has_vector:
                vecs.append(lex.vector)
        if not vecs:
            return np.zeros(self.dimension, dtype=np.float32)
        v = np.mean(np.asarray(vecs, dtype=np.float32), axis=0)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v


@dataclass(frozen=True)
class IndexManifest:
    model_id: str
    preprocessing: str
    dimension: int
    corpus_hash: str

    @property
    def version(self) -> str:
        return f"{self.model_id}|{self.preprocessing}|{self.corpus_hash[:12]}"


class VectorIndex:
    """Matrix of normalised document vectors with a compatibility manifest."""

    def __init__(self, ids: list[str], matrix: np.ndarray, manifest: IndexManifest):
        if matrix.shape != (len(ids), manifest.dimension):
            raise ValueError("matrix shape does not match ids/manifest")
        self.ids = ids
        self.matrix = matrix
        self.manifest = manifest

    @classmethod
    def build(cls, texts: dict[str, str], encoder) -> VectorIndex:
        ids = sorted(texts)
        payload = json.dumps([[i, texts[i]] for i in ids]).encode("utf-8")
        corpus_hash = hashlib.sha256(payload).hexdigest()
        matrix = (
            np.vstack([encoder.encode(texts[i]) for i in ids])
            if ids
            else np.zeros((0, encoder.dimension), dtype=np.float32)
        )
        manifest = IndexManifest(encoder.model_id, PREPROCESSING_VERSION, encoder.dimension, corpus_hash)
        return cls(ids, matrix.astype(np.float32), manifest)

    def top_k(self, query_vec: np.ndarray, depth: int) -> list[tuple[str, float]]:
        if len(self.ids) == 0:
            return []
        sims = self.matrix @ query_vec.astype(np.float32)
        order = np.lexsort((np.array(self.ids), -sims))[:depth]  # ties broken by ID
        return [(self.ids[i], float(sims[i])) for i in order]
