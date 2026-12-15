"""Catalogue repository: stands in for CKAN package_show over PostgreSQL."""

from __future__ import annotations

import copy
import json
from pathlib import Path


class CatalogueRepository:
    def __init__(self, records: list[dict]):
        self._by_id = {r["id"]: r for r in records}

    @classmethod
    def from_json(cls, path: str | Path) -> "CatalogueRepository":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get(self, package_id: str) -> dict | None:
        rec = self._by_id.get(package_id)
        return copy.deepcopy(rec) if rec is not None else None

    def all(self) -> list[dict]:
        return [copy.deepcopy(r) for r in self._by_id.values()]

    def ids(self) -> set[str]:
        return set(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)
