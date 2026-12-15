"""Privacy rules: what may be sent to the AI component (R9, TC-24)."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s-]{7,}\d)(?!\w)")
EMBEDDING_FIELDS = ("title", "notes")          # maintainer fields are excluded


def mask_pii(text: str) -> tuple[str, bool]:
    """Return (masked_text, was_masked)."""
    masked = _EMAIL.sub("[EMAIL]", text)
    masked = _PHONE.sub("[PHONE]", masked)
    return masked, masked != text


def build_embedding_text(record: dict) -> str:
    """Text used to embed a dataset: no maintainer name, email or phone."""
    parts = [record.get(f) or "" for f in EMBEDDING_FIELDS]
    parts.append(" ".join(t.replace("-", " ") for t in record.get("tags", [])))
    parts.extend(r.get("description", "") for r in record.get("resources", []))
    text = " ".join(p for p in parts if p)
    return mask_pii(text)[0]
