"""Confidence threshold rule for semantic-only candidates (R7, TC-12/13/29).

Rule: a candidate found ONLY by the semantic path is accepted into the
ranked list when similarity >= threshold. Below the threshold it is not
applied automatically; it is returned as 'pending review'. Candidates also
found by keyword search never need review (keyword evidence exists).
"""

from __future__ import annotations

AUTO = "auto"
REVIEW = "pending_review"


def classify(similarity: float, in_keyword_results: bool, threshold: float) -> str:
    if in_keyword_results:
        return AUTO
    return AUTO if similarity >= threshold else REVIEW
