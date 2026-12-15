"""Current-record eligibility and explicit filters (R5). CKAN-equivalent rules."""

from __future__ import annotations


def is_visible(record: dict | None, user_orgs: frozenset = frozenset()) -> bool:
    if record is None or record.get("state") != "active":
        return False
    if record.get("private"):
        return record.get("organization") in user_orgs
    return True


def matches_filters(record: dict, filters: dict) -> bool:
    org = filters.get("organization")
    if org and record.get("organization") != org:
        return False
    fmt = filters.get("format")
    return not fmt or fmt in {r.get("format") for r in record.get("resources", [])}


def gate(ids, repository, filters: dict, user_orgs: frozenset = frozenset()) -> list[str]:
    """Keep order; drop missing, deleted, private (unless member) and filtered-out IDs."""
    out, seen = [], set()
    for pid in ids:
        if pid in seen:
            continue
        rec = repository.get(pid)
        if is_visible(rec, user_orgs) and matches_filters(rec, filters):
            out.append(pid)
            seen.add(pid)
    return out
