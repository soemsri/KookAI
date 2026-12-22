"""Source registry CRUD (separate from Content - spec 3.1)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from ..contracts import Source, SourceStatus, SourceType, UrlKind


def _now() -> str:
    return datetime.now(UTC).isoformat()


def upsert_source(conn: sqlite3.Connection, source: Source) -> Source:
    now = _now()
    with conn:
        conn.execute(
            """INSERT INTO sources (id, url, source_type, url_kind, schedule, timezone_hint,
                                    credential_ref, status, notes, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                   url=excluded.url, source_type=excluded.source_type, url_kind=excluded.url_kind,
                   schedule=excluded.schedule, timezone_hint=excluded.timezone_hint,
                   credential_ref=excluded.credential_ref, notes=excluded.notes,
                   updated_at=excluded.updated_at""",
            (
                source.id, source.url, source.source_type.value, source.url_kind.value,
                source.schedule, source.timezone_hint, source.credential_ref,
                source.status.value, source.notes,
                source.created_at.isoformat() if source.created_at else now, now,
            ),
        )
    return get_source(conn, source.id)


def get_source(conn: sqlite3.Connection, source_id: str) -> Source | None:
    row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    return row_to_source(row) if row else None


def list_sources(conn: sqlite3.Connection, status: str | None = None, limit: int = 200) -> list[Source]:
    sql = "SELECT * FROM sources"
    params: list = []
    if status:
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY id LIMIT ?"
    params.append(limit)
    return [row_to_source(r) for r in conn.execute(sql, params).fetchall()]


def set_source_status(conn: sqlite3.Connection, source_id: str, status: SourceStatus) -> bool:
    with conn:
        cur = conn.execute(
            "UPDATE sources SET status = ?, updated_at = ? WHERE id = ?",
            (status.value, _now(), source_id),
        )
    return cur.rowcount == 1


def set_source_cursor(conn: sqlite3.Connection, source_id: str, cursor: str | None) -> None:
    """Persist discovery cursor. Called ONLY after item jobs are durably enqueued."""
    with conn:
        conn.execute(
            "UPDATE sources SET cursor = ?, updated_at = ? WHERE id = ?",
            (cursor, _now(), source_id),
        )


def get_source_cursor(conn: sqlite3.Connection, source_id: str) -> str | None:
    row = conn.execute("SELECT cursor FROM sources WHERE id = ?", (source_id,)).fetchone()
    return row["cursor"] if row else None


def update_source_etag(conn: sqlite3.Connection, source_id: str, etag: str | None, last_modified: str | None) -> None:
    with conn:
        conn.execute(
            "UPDATE sources SET etag = ?, last_modified = ?, updated_at = ? WHERE id = ?",
            (etag, last_modified, _now(), source_id),
        )


def row_to_source(row: sqlite3.Row) -> Source:
    return Source(
        id=row["id"],
        url=row["url"],
        source_type=SourceType(row["source_type"]),
        url_kind=UrlKind(row["url_kind"]),
        schedule=row["schedule"],
        timezone_hint=row["timezone_hint"],
        credential_ref=row["credential_ref"],
        status=SourceStatus(row["status"]),
        notes=row["notes"] or "",
        created_at=_parse(row["created_at"]),
        updated_at=_parse(row["updated_at"]),
    )


def _parse(value):
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
