"""Configuration loaded from environment variables.

Secrets (remote API key, query HMAC secret) are read from the environment
only. They are never hard-coded, never logged and excluded from repr().
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_TRUE = {"1", "true", "yes", "on"}


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines into os.environ without overriding real env vars."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    ai_enabled: bool = True
    provider: str = "spacy_local"  # spacy_local | http | mock
    model_name: str = "en_core_web_md"
    encoder: str = "mean"  # mean (A3 and A4) | sif (A4 attempt 1, rejected)
    calibration: str = "zscore"  # zscore (A4, V2) | none (A3, V1)
    calibration_scale: float = 2.0  # A4 V2, tuned on A3 dev split
    remote_url: str = ""
    remote_api_key: str = field(default="", repr=False)
    semantic_deadline_s: float = 1.0  # R6
    confidence_threshold: float = 0.40  # A4 V2, tuned on A3 dev split (V1 used 0.55)
    rrf_k: int = 60
    candidate_depth: int = 50
    page_size: int = 10
    max_query_chars: int = 500  # R2
    corpus_path: str = "data/corpus.json"
    synonyms_path: str = "data/synonyms.json"
    feedback_db: str = "logs/feedback.sqlite3"
    log_path: str = "logs/search.log"
    hmac_secret: str = field(default="dev-only-not-secret", repr=False)

    @classmethod
    def from_env(cls, env: dict | None = None) -> Settings:
        e = os.environ if env is None else env

        def get(name, default):
            return e.get(f"HYBRID_{name}", default)

        return cls(
            ai_enabled=str(get("AI_ENABLED", "true")).lower() in _TRUE,
            provider=get("PROVIDER", "spacy_local"),
            model_name=get("MODEL_NAME", "en_core_web_md"),
            encoder=get("ENCODER", "mean"),
            calibration=get("CALIBRATION", "zscore"),
            calibration_scale=float(get("CALIBRATION_SCALE", 2.0)),
            remote_url=get("REMOTE_URL", ""),
            remote_api_key=get("REMOTE_API_KEY", ""),
            semantic_deadline_s=float(get("SEMANTIC_DEADLINE_S", 1.0)),
            confidence_threshold=float(get("CONFIDENCE_THRESHOLD", 0.40)),
            rrf_k=int(get("RRF_K", 60)),
            candidate_depth=int(get("CANDIDATE_DEPTH", 50)),
            page_size=int(get("PAGE_SIZE", 10)),
            max_query_chars=int(get("MAX_QUERY_CHARS", 500)),
            corpus_path=get("CORPUS_PATH", "data/corpus.json"),
            synonyms_path=get("SYNONYMS_PATH", "data/synonyms.json"),
            feedback_db=get("FEEDBACK_DB", "logs/feedback.sqlite3"),
            log_path=get("LOG_PATH", "logs/search.log"),
            hmac_secret=get("QUERY_HMAC_SECRET", "dev-only-not-secret"),
        )
