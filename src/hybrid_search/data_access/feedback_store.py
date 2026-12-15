"""SQLite store for search_event, search_feedback and review_queue (A2 Q3a)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS search_event (
  request_id TEXT PRIMARY KEY, model_version TEXT, query_hmac TEXT NOT NULL,
  mode TEXT NOT NULL, fallback INTEGER NOT NULL, duration_ms REAL, error_code TEXT,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS review_queue (
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL REFERENCES search_event(request_id),
  package_id TEXT, kind TEXT NOT NULL, similarity REAL, model_version TEXT,
  status TEXT NOT NULL DEFAULT 'pending_review', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS search_feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT REFERENCES search_event(request_id),
  package_id TEXT, judgment INTEGER NOT NULL CHECK (judgment BETWEEN 0 AND 2),
  decision TEXT NOT NULL, corrected_value TEXT, reviewer_id TEXT, created_at TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class FeedbackStore:
    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def record_event(self, request_id, model_version, query_hmac, mode, fallback, duration_ms, error_code):
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO search_event VALUES (?,?,?,?,?,?,?,?)",
                (request_id, model_version, query_hmac, mode, int(fallback), duration_ms, error_code, _now()),
            )

    def enqueue_review(self, request_id, package_id, kind, similarity, model_version) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO review_queue (request_id, package_id, kind, similarity, model_version,"
                " created_at) VALUES (?,?,?,?,?,?)",
                (request_id, package_id, kind, similarity, model_version, _now()),
            )
            return int(cur.lastrowid)

    def pending_reviews(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM review_queue WHERE status='pending_review' ORDER BY id")
            return [dict(r) for r in rows]

    def decide_review(
        self,
        review_id: int,
        decision: str,
        reviewer_id: str,
        judgment: int,
        corrected_value: str | None = None,
    ) -> None:
        if decision not in {"accepted", "corrected", "rejected"}:
            raise ValueError("decision must be accepted, corrected or rejected")
        with self._lock, self._conn:
            row = self._conn.execute("SELECT * FROM review_queue WHERE id=?", (review_id,)).fetchone()
            if row is None:
                raise KeyError(review_id)
            self._conn.execute("UPDATE review_queue SET status=? WHERE id=?", (decision, review_id))
            self._conn.execute(
                "INSERT INTO search_feedback (request_id, package_id, judgment, decision, corrected_value,"
                " reviewer_id, created_at) VALUES (?,?,?,?,?,?,?)",
                (
                    row["request_id"],
                    row["package_id"],
                    judgment,
                    decision,
                    corrected_value,
                    reviewer_id,
                    _now(),
                ),
            )

    def add_user_feedback(self, request_id, package_id, judgment: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO search_feedback (request_id, package_id, judgment, decision, created_at)"
                " VALUES (?,?,?,?,?)",
                (request_id, package_id, int(judgment), "user_feedback", _now()),
            )

    def feedback(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT * FROM search_feedback ORDER BY id")]

    def events(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT * FROM search_event")]
