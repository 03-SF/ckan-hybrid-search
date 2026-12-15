"""Validate what the AI component returned before it is used (TC-07, 11, 23)."""

from __future__ import annotations

import math

from hybrid_search.ai.interface import SemanticResult


class AIOutputRejectedError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def validate_semantic_output(result, known_ids: set[str], expected_version: str, depth: int) -> None:
    if not isinstance(result, SemanticResult):
        raise AIOutputRejectedError("wrong_result_type")
    if result.model_version != expected_version:
        raise AIOutputRejectedError("model_version_mismatch")
    if len(result.candidates) > depth:
        raise AIOutputRejectedError("too_many_candidates")
    seen = set()
    for c in result.candidates:
        if c.package_id not in known_ids:
            raise AIOutputRejectedError("unknown_dataset_id")
        if c.package_id in seen:
            raise AIOutputRejectedError("duplicate_dataset_id")
        seen.add(c.package_id)
        s = c.similarity
        if not isinstance(s, (int, float)) or not math.isfinite(s) or not -1.0001 <= s <= 1.0001:
            raise AIOutputRejectedError("similarity_out_of_range")
