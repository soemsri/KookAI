"""SQLite (WAL) database layer. One connection guarded by an RLock — safe for
the API thread + worker threads in a single process. Swap for PostgreSQL by
replacing `connect` if scale demands it (schema is plain SQL)."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS settings(
  key        TEXT PRIMARY KEY,
  value      TEXT NOT NULL,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS sources(
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  url        TEXT NOT NULL UNIQUE,
  enabled    INTEGER NOT NULL DEFAULT 1,
  note       TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Durable work queue with lease + fencing.
CREATE TABLE IF NOT EXISTS jobs(
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  idempotency_key TEXT NOT NULL UNIQUE,
  run_id          TEXT,
  source_url      TEXT NOT NULL,
  url             TEXT NOT NULL,
  status          TEXT NOT NULL DEFAULT 'pending',
                  -- pending|running|success|failed|blocked|dlq|cancelled
  attempts        INTEGER NOT NULL DEFAULT 0,
  max_retries     INTEGER NOT NULL DEFAULT 2,
  lease_token     TEXT,
  fence_token     INTEGER NOT NULL DEFAULT 0,
  leased_by       TEXT,
  leased_until    REAL,
  last_error      TEXT,
  http_status     INTEGER,
  next_attempt_at REAL NOT NULL DEFAULT 0,
  created_at      TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_run ON jobs(run_id, status);

-- Bronze: untouched raw payload, kept for replay without re-hitting the web.
CREATE TABLE IF NOT EXISTS raw_bronze(
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id       INTEGER,
  url          TEXT NOT NULL,
  http_status  INTEGER,
  content_type TEXT,
  body         BLOB,
  fetched_at   REAL NOT NULL
);

-- Dead-letter queue: parse/quality failures, kept for inspection & repair.
CREATE TABLE IF NOT EXISTS dlq(
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id     INTEGER,
  url        TEXT NOT NULL,
  reason     TEXT NOT NULL,
  detail     TEXT,
  raw_id     INTEGER,
  created_at REAL NOT NULL
);

-- Gold: clean, deduped, UPSERT-target.
CREATE TABLE IF NOT EXISTS articles(
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  source_url   TEXT NOT NULL UNIQUE,
  title        TEXT NOT NULL DEFAULT '',
  body         TEXT NOT NULL DEFAULT '',
  published_at TEXT,
  content_hash TEXT NOT NULL UNIQUE,
  media_urls   TEXT NOT NULL DEFAULT '[]',
  word_count   INTEGER NOT NULL DEFAULT 0,
  fetched_at   REAL,
  updated_at   REAL
);

CREATE TABLE IF NOT EXISTS events(
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  ts      REAL NOT NULL,
  run_id  TEXT,
  level   TEXT NOT NULL DEFAULT 'info',
  kind    TEXT NOT NULL,
  message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts DESC);

CREATE TABLE IF NOT EXISTS heartbeats(
  worker_id   TEXT PRIMARY KEY,
  ts          REAL NOT NULL,
  state       TEXT NOT NULL DEFAULT 'idle',
  current_url TEXT
);

CREATE TABLE IF NOT EXISTS runs(
  id          TEXT PRIMARY KEY,
  state       TEXT NOT NULL,          -- running|paused|draining|stopped|finished
  config_json TEXT NOT NULL,
  started_at  REAL NOT NULL,
  ended_at    REAL
);
"""


class FencedError(Exception):
    """Raised when a write arrives with a stale lease/fence token (HTTP 409)."""


class LeaseLostError(FencedError):
    pass


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- raw helpers -------------------------------------------------------
    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur

    def executemany(self, sql: str, seq: list[tuple]) -> None:
        with self._lock:
            self._conn.executemany(sql, seq)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def query_one(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def query_all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # -- domain ops --------------------------------------------------------
    def log_event(self, kind: str, message: str, level: str = "info", run_id: str | None = None):
        self.execute(
            "INSERT INTO events(ts, run_id, level, kind, message) VALUES(?,?,?,?,?)",
            (time.time(), run_id, level, kind, message),
        )
        self.commit()

    def close(self):
        with self._lock:
            self._conn.close()