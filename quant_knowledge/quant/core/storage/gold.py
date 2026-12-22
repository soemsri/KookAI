"""Gold (Clean) storage: idempotent UPSERT + change log + transactional outbox.

Guarantees:
- `idempotency_key` UNIQUE: re-ingesting the same content never duplicates rows.
- Change log + outbox rows are written in the SAME transaction as the Gold
  upsert (transactional outbox -> at-least-once delivery to Kafka/webhooks).
- A refetch that yields empty/rejected data NEVER overwrites a previously
  accepted good record (spec 6.5).
- ContentAlias conflicts are reported, never silently merged.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from ..contracts import Content
from ..ids import new_id


class AliasConflictError(Exception):
    """Two different content identities claim the same alias URL."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def upsert_content(
    conn: sqlite3.Connection,
    content: Content,
    *,
    idempotency_key: str,
    event_payload: dict | None = None,
) -> str:
    """Upsert clean content. Returns 'inserted' | 'updated' | 'unchanged' | 'skipped_guard'.

    Raises AliasConflictError when an alias URL is already bound to a different
    content id (identity conflict - reported, not merged).
    """
    now = _now()
    if not content.id:
        content.id = new_id("cnt")  # never insert a NULL identity
    with conn:  # single transaction: gold row + change log + outbox
        existing = conn.execute(
            "SELECT id, version, quality_status, body, title FROM content WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()

        if existing is None:
            # Check id by primary key too (same content, new idempotency key).
            existing = conn.execute(
                "SELECT id, version, quality_status, body, title FROM content WHERE id = ?",
                (content.id,),
            ).fetchone()

        if existing is not None:
            # Guard: never overwrite a good accepted record with empty/degenerate data.
            new_body = (content.body or "").strip()
            if existing["quality_status"] == "accepted" and not new_body and not content.title:
                return "skipped_guard"
            new_version = int(existing["version"]) + 1
            conn.execute(
                """UPDATE content SET
                       title=?, body=?, published_iso=?, published_date_only=?, original_date=?,
                       timezone_assumption=?, price=?, currency=?, area_sq_meters=?, media_urls=?,
                       category=?, page_type=?, quality_status=?, content_hash=?, idempotency_key=?,
                       version=?, warnings=?, extraction_method=?, schema_valid=?, fetched_at=?, updated_at=?
                   WHERE id=?""",
                (
                    content.title or existing["title"],
                    new_body or existing["body"],
                    content.published.iso_datetime if content.published else None,
                    content.published.iso_date if content.published else None,
                    content.published.original if content.published else None,
                    content.published.timezone_assumption if content.published else None,
                    content.price,
                    content.currency,
                    content.area_sq_meters,
                    json.dumps([m.model_dump() for m in content.media_urls], ensure_ascii=False),
                    content.category,
                    content.page_type,
                    content.quality_status,
                    content.content_hash,
                    idempotency_key,
                    new_version,
                    json.dumps(content.warnings, ensure_ascii=False),
                    content.extraction_method,
                    1 if content.schema_valid else 0,
                    content.fetched_at.isoformat() if content.fetched_at else None,
                    now,
                    existing["id"],
                ),
            )
            content_id = existing["id"]
            action = "update"
        else:
            content_id = content.id
            action = "insert"
            new_version = content.version
            conn.execute(
                """INSERT INTO content (
                       id, source_id, source_url, final_url, title, body,
                       published_iso, published_date_only, original_date, timezone_assumption,
                       price, currency, area_sq_meters, media_urls, category, page_type,
                       quality_status, content_hash, idempotency_key, version, warnings,
                       extraction_method, schema_valid, fetched_at, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(idempotency_key) DO NOTHING""",
                (
                    content_id, content.source_id, content.source_url, content.final_url,
                    content.title, content.body,
                    content.published.iso_datetime if content.published else None,
                    content.published.iso_date if content.published else None,
                    content.published.original if content.published else None,
                    content.published.timezone_assumption if content.published else None,
                    content.price, content.currency, content.area_sq_meters,
                    json.dumps([m.model_dump() for m in content.media_urls], ensure_ascii=False),
                    content.category, content.page_type, content.quality_status,
                    content.content_hash, idempotency_key, content.version,
                    json.dumps(content.warnings, ensure_ascii=False),
                    content.extraction_method, 1 if content.schema_valid else 0,
                    content.fetched_at.isoformat() if content.fetched_at else None,
                    now, now,
                ),
            )
            if conn.execute("SELECT changes()").fetchone()[0] == 0:
                return "unchanged"

        # Content aliases (dedup identities). Conflict -> raise, never merge.
        for alias in _alias_urls(content):
            row = conn.execute(
                "SELECT content_id FROM content_aliases WHERE alias_url = ?", (alias,)
            ).fetchone()
            if row is not None and row["content_id"] != content_id:
                raise AliasConflictError(
                    f"alias {alias} already bound to content {row['content_id']}, refusing merge"
                )
            conn.execute(
                """INSERT INTO content_aliases (content_id, alias_url, source_id, created_at)
                   VALUES (?,?,?,?) ON CONFLICT(alias_url) DO NOTHING""",
                (content_id, alias, content.source_id, now),
            )

        conn.execute(
            "INSERT INTO change_log (content_id, action, version, summary, created_at) VALUES (?,?,?,?,?)",
            (content_id, action, content.version if action == "insert" else new_version,
             f"{action} {content.source_url}", now),
        )
        conn.execute(
            """INSERT INTO outbox (event_type, entity, entity_id, payload, created_at)
               VALUES (?, 'content', ?, ?, ?)""",
            (
                f"content.{action}ed" if action != "insert" else "content.inserted",
                content_id,
                json.dumps(event_payload or {"source_url": content.source_url, "title": content.title},
                           ensure_ascii=False, default=str),
                now,
            ),
        )
    # Documented contract: 'inserted' | 'updated' | 'unchanged' | 'skipped_guard'
    return {"insert": "inserted", "update": "updated"}.get(action, action)


def _alias_urls(content: Content) -> list[str]:
    from ..ids import canonical_url

    urls = {canonical_url(content.source_url)} if content.source_url else set()
    for alias in content.aliases:
        urls.add(canonical_url(alias))
    if content.final_url:
        urls.add(canonical_url(content.final_url))
    return sorted(u for u in urls if u)


def get_content(conn: sqlite3.Connection, content_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM content WHERE id = ?", (content_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["media_urls"] = json.loads(d.get("media_urls") or "[]")
    d["warnings"] = json.loads(d.get("warnings") or "[]")
    return d


def list_content(
    conn: sqlite3.Connection,
    *,
    cursor: str | None = None,
    limit: int = 50,
    source_id: str | None = None,
    category: str | None = None,
    quality_status: str | None = None,
) -> tuple[list[dict], str | None]:
    """Cursor pagination (keyset on id). Returns (rows, next_cursor)."""
    clauses = ["quality_status != 'quarantined'"]
    params: list = []
    if source_id:
        clauses.append("source_id = ?")
        params.append(source_id)
    if category:
        clauses.append("category = ?")
        params.append(category)
    if quality_status:
        clauses.append("quality_status = ?")
        params.append(quality_status)
    if cursor:
        clauses.append("id > ?")
        params.append(cursor)
    params.append(limit + 1)
    sql = f"SELECT * FROM content WHERE {' AND '.join(clauses)} ORDER BY id LIMIT ?"
    rows = conn.execute(sql, params).fetchall()
    items = []
    for r in rows[:limit]:
        d = dict(r)
        d["media_urls"] = json.loads(d.get("media_urls") or "[]")
        d["warnings"] = json.loads(d.get("warnings") or "[]")
        items.append(d)
    next_cursor = items[-1]["id"] if len(rows) > limit else None
    return items, next_cursor


def drain_outbox(conn: sqlite3.Connection, limit: int = 100) -> list[dict]:
    """Read undelivered outbox events (consumer does dedup downstream)."""
    rows = conn.execute(
        "SELECT * FROM outbox WHERE delivered_at IS NULL ORDER BY id LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def mark_outbox_delivered(conn: sqlite3.Connection, ids: list[int]) -> None:
    now = _now()
    with conn:
        conn.executemany("UPDATE outbox SET delivered_at = ? WHERE id = ?", [(now, i) for i in ids])


def quarantine_record(
    conn: sqlite3.Connection,
    *,
    source_url: str,
    reason: str,
    rule_version: str,
    detail: str = "",
    payload: dict | None = None,
) -> int:
    """Send bad data to Quarantine/DLQ. Never touches Gold."""
    now = _now()
    with conn:
        cur = conn.execute(
            """INSERT INTO quarantine (source_url, reason, rule_version, detail, payload, created_at)
               VALUES (?,?,?,?,?,?)""",
            (source_url, reason, rule_version, detail,
             json.dumps(payload or {}, ensure_ascii=False, default=str), now),
        )
        conn.execute(
            """INSERT INTO outbox (event_type, entity, entity_id, payload, created_at)
               VALUES ('content.quarantined', 'quarantine', ?, ?, ?)""",
            (str(cur.lastrowid), json.dumps({"reason": reason, "source_url": source_url}, ensure_ascii=False), now),
        )
    return int(cur.lastrowid)
