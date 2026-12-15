"""Structured JSON-lines logging with secret/PII redaction (TC-17)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
from pathlib import Path

_SENSITIVE_KEYS = {"api_key", "password", "token", "authorization", "query", "q", "email"}
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def query_hmac(secret: str, text: str) -> str:
    return hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        payload.update(redact(getattr(record, "fields", {})))
        return json.dumps(payload, sort_keys=True)


def redact(fields: dict) -> dict:
    out = {}
    for k, v in fields.items():
        if k.lower() in _SENSITIVE_KEYS:
            out[k] = "[REDACTED]"
        elif isinstance(v, str):
            out[k] = _EMAIL.sub("[EMAIL]", v)
        else:
            out[k] = v
    return out


def get_logger(path: str, name: str = "hybrid_search") -> logging.Logger:
    logger = logging.getLogger(f"{name}:{path}")
    if not logger.handlers:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
