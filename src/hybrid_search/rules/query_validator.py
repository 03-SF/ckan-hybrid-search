"""Input validation before any retrieval or AI call (R2, TC-01..05)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ALLOWED_MODES = {"hybrid", "conventional"}
ALLOWED_FILTERS = {"organization", "format"}
ALLOWED_ORGS = {"sea", "wro", "mwu", "ccs", "lbd", "eso"}
ALLOWED_FORMATS = {"CSV", "JSON", "API", "SHP", "XLSX", "PDF", "GEOJSON", "NETCDF"}
MIN_PAGE, MAX_PAGE = 1, 50
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SCRIPT = re.compile(r"<\s*/?\s*script\b|javascript:|on\w+\s*=", re.IGNORECASE)
_TAG = re.compile(r"<[^>]{0,200}>")


class ValidationError(ValueError):
    def __init__(self, field_name: str, message: str):
        super().__init__(f"{field_name}: {message}")
        self.field = field_name
        self.message = message


@dataclass(frozen=True)
class ValidatedQuery:
    text: str
    mode: str
    filters: dict = field(default_factory=dict)
    page: int = 1


def _clean_text(raw, max_chars: int) -> str:
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        raise ValidationError("q", "query must be text")
    if len(raw) > max_chars:
        raise ValidationError("q", f"query longer than {max_chars} characters")
    if _SCRIPT.search(raw):
        raise ValidationError("q", "query contains unsafe markup")
    text = _CONTROL.sub(" ", raw)
    text = _TAG.sub(" ", text)
    return " ".join(text.split())


def _validate_page(raw) -> int:
    if raw is None or raw == "":
        return 1
    if isinstance(raw, bool):
        raise ValidationError("page", "page must be a whole number")
    if isinstance(raw, str):
        if not raw.strip().lstrip("-").isdigit():
            raise ValidationError("page", "page must be a whole number")
        raw = int(raw)
    if not isinstance(raw, int):
        raise ValidationError("page", "page must be a whole number")
    if not MIN_PAGE <= raw <= MAX_PAGE:
        raise ValidationError("page", f"page must be between {MIN_PAGE} and {MAX_PAGE}")
    return raw


def _validate_filters(raw) -> dict:
    if raw in (None, ""):
        return {}
    if not isinstance(raw, dict):
        raise ValidationError("filters", "filters must be a mapping")
    out = {}
    for key, value in raw.items():
        if value in (None, ""):
            continue
        if key not in ALLOWED_FILTERS:
            raise ValidationError(key, "unsupported filter")
        if not isinstance(value, str):
            raise ValidationError(key, "filter value must be text")
        if key == "organization":
            if value not in ALLOWED_ORGS:
                raise ValidationError(key, "unknown organization")
            out[key] = value
        else:
            if value.upper() not in ALLOWED_FORMATS:
                raise ValidationError(key, "unknown format")
            out[key] = (
                "GeoJSON"
                if value.upper() == "GEOJSON"
                else ("NetCDF" if value.upper() == "NETCDF" else value.upper())
            )
    return out


def validate_request(raw: dict, max_chars: int = 500) -> ValidatedQuery:
    """Validate a raw search request. Raises ValidationError naming the field."""
    if not isinstance(raw, dict):
        raise ValidationError("request", "request must be a mapping")
    mode = raw.get("mode", "hybrid")
    if mode not in ALLOWED_MODES:
        raise ValidationError("mode", "mode must be hybrid or conventional")
    if "q" not in raw:
        raise ValidationError("q", "required field missing")
    text = _clean_text(raw.get("q"), max_chars)
    if mode == "hybrid" and not text:
        raise ValidationError("q", "hybrid search needs 1-500 non-blank characters")
    return ValidatedQuery(
        text=text,
        mode=mode,
        filters=_validate_filters(raw.get("filters")),
        page=_validate_page(raw.get("page")),
    )
