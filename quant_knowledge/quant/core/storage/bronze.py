"""Bronze (Raw) storage: keep the original fetched payload so parser/cleansing
rules can be re-run (REPLAY) without hitting the target site again."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime


def _now() -> str:
    return datetime.now(UTC).isoformat()


def save_raw(
    conn: sqlite3.Connection,
    *,
    source_id: str | None,
    source_url: str,
    final_url: str | None,
    http_status: int | None,
    content_type: str | None,
    body: str,
    etag: str | None = None,
    last_modified: str | None = None,
    job_id: str | None = None,
) -> int:
    """Persist the raw evidence. Returns the bronze row id."""
    cur = conn.execute(
        """INSERT INTO bronze (source_id, source_url, final_url, http_status, content_type,
                               etag, last_modified, body, body_bytes, fetched_at, job_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(source_url, fetched_at, job_id) DO UPDATE SET
               body = excluded.body, body_bytes = excluded.body_bytes""",
        (
            source_id, source_url, final_url, http_status, content_type,
            etag, last_modified, body, len(body.encode("utf-8")), _now(), job_id,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_raw(conn: sqlite3.Connection, bronze_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM bronze WHERE id = ?", (bronze_id,)).fetchone()
    return dict(row) if row else None


def list_raw_for_source(conn: sqlite3.Connection, source_id: str, limit: int = 50) -> list[dict]:
    """All raw evidence captured for a source (sitemap/feed + every item URL)."""
    rows = conn.execute(
        "SELECT id, source_url, final_url, http_status, fetched_at, job_id, body_bytes "
        "FROM bronze WHERE source_id = ? ORDER BY id DESC LIMIT ?",
        (source_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def latest_good_for_source(conn: sqlite3.Connection, source_url: str) -> dict | None:
    """Most recent bronze row with a 2xx/304 status - used for replay."""
    row = conn.execute(
        "SELECT * FROM bronze WHERE source_url = ? AND http_status BETWEEN 200 AND 399 "
        "ORDER BY id DESC LIMIT 1",
        (source_url,),
    ).fetchone()
    return dict(row) if row else None


def encode_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
