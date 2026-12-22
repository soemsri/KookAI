"""SQLite storage engine (lean mode): WAL, schema, migrations.

PostgreSQL is the enterprise target (`SELECT ... FOR UPDATE SKIP LOCKED`);
this lean build uses SQLite in WAL mode. Atomicity for queue claims comes from
guarded UPDATEs (`WHERE state='queued'` + rowcount check) inside committed
transactions, which gives single-writer crash-resilient semantics for 10-50
sources.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    source_type TEXT NOT NULL,
    url_kind TEXT NOT NULL,
    schedule TEXT NOT NULL DEFAULT 'daily',
    timezone_hint TEXT,
    credential_ref TEXT,
    status TEXT NOT NULL DEFAULT 'draft',
    notes TEXT NOT NULL DEFAULT '',
    etag TEXT,
    last_modified TEXT,
    cursor TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    queue_name TEXT NOT NULL DEFAULT 'daily',
    kind TEXT NOT NULL,
    source_id TEXT NOT NULL,
    item_ref TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    run_after TEXT,
    lease_token TEXT,
    lease_owner TEXT,
    lease_expires_at TEXT,
    fence_token INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    error_class TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs (queue_name, state, run_after);
CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs (source_id, state);

CREATE TABLE IF NOT EXISTS bronze (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT,
    source_url TEXT NOT NULL,
    final_url TEXT,
    http_status INTEGER,
    content_type TEXT,
    etag TEXT,
    last_modified TEXT,
    body TEXT,                -- raw HTML/JSON/XML/text evidence (replayable)
    body_bytes INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,
    job_id TEXT,
    UNIQUE(source_url, fetched_at, job_id)
);
CREATE INDEX IF NOT EXISTS idx_bronze_url ON bronze (source_url);

CREATE TABLE IF NOT EXISTS content (
    id TEXT PRIMARY KEY,
    source_id TEXT,
    source_url TEXT NOT NULL,
    final_url TEXT,
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    published_iso TEXT,
    published_date_only TEXT,
    original_date TEXT,
    timezone_assumption TEXT,
    price REAL,
    currency TEXT,
    area_sq_meters REAL,
    media_urls TEXT NOT NULL DEFAULT '[]',   -- JSON list of MediaRef
    category TEXT,
    page_type TEXT NOT NULL DEFAULT 'unknown',
    quality_status TEXT NOT NULL DEFAULT 'unassessed',
    content_hash TEXT,
    idempotency_key TEXT UNIQUE,
    version INTEGER NOT NULL DEFAULT 1,
    warnings TEXT NOT NULL DEFAULT '[]',     -- JSON list
    extraction_method TEXT,
    schema_valid INTEGER NOT NULL DEFAULT 1,
    fetched_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_content_hash ON content (content_hash);
CREATE INDEX IF NOT EXISTS idx_content_source ON content (source_id);

CREATE TABLE IF NOT EXISTS content_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_id TEXT NOT NULL,
    alias_url TEXT NOT NULL UNIQUE,
    source_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS change_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_id TEXT NOT NULL,
    action TEXT NOT NULL,          -- insert|update|rejected
    version INTEGER NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    entity TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    delivered_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_outbox_undelivered ON outbox (delivered_at) WHERE delivered_at IS NULL;

CREATE TABLE IF NOT EXISTS quarantine (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_url TEXT NOT NULL,
    reason TEXT NOT NULL,
    rule_version TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metric_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    value REAL NOT NULL DEFAULT 1,
    labels TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_metric_name ON metric_events (name, created_at);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    status_code INTEGER NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open (and initialize) the SQLite database in WAL mode."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: the API serves sync endpoints from FastAPI's
    # threadpool and TestClient portals run in worker threads, so one shared
    # connection is used across threads by design. SQLite itself serializes
    # writes (WAL + busy_timeout); our transactions are short and guarded.
    # The enterprise target remains Postgres (see module docstring).
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    cur = conn.execute("SELECT value FROM schema_meta WHERE key='version'")
    row = cur.fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO schema_meta (key, value) VALUES ('version', ?)", (str(SCHEMA_VERSION),)
        )
    conn.commit()
