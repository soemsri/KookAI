"""Durable job queue on SQLite.

Guarantees:
- `idempotency_key` UNIQUE → duplicate seeds are no-ops (INSERT OR IGNORE).
- Lease: a worker claims a job with a random `lease_token` + monotonic
  `fence_token`. Any result commit must present BOTH; a stale worker (whose
  lease was reclaimed after timeout) gets FencedError → surfaced as HTTP 409.
- Atomic claim via UPDATE...WHERE status='pending' in one transaction.
"""
from __future__ import annotations

import time
import uuid
from typing import Optional

from .db import Database, FencedError


class JobQueue:
    LEASE_SECONDS = 120.0

    def __init__(self, db: Database):
        self.db = db

    # -- seeding -----------------------------------------------------------
    def seed(self, run_id: str, source_url: str, url: str, max_retries: int,
             idempotency_key: Optional[str] = None) -> bool:
        """Insert a job; returns False if the idempotency key already existed."""
        key = idempotency_key or f"{run_id}:{url}"
        cur = self.db.execute(
            "INSERT OR IGNORE INTO jobs(idempotency_key, run_id, source_url, url, max_retries) "
            "VALUES(?,?,?,?,?)",
            (key, run_id, source_url, url, max_retries),
        )
        self.db.commit()
        return cur.rowcount > 0

    # -- claiming ----------------------------------------------------------
    def claim(self, worker_id: str, now: Optional[float] = None) -> Optional[dict]:
        """Atomically lease the next runnable job. Returns job dict or None."""
        now = now if now is not None else time.time()
        with self.db._lock:
            # reclaim expired leases first (crashed worker)
            self.db.execute(
                "UPDATE jobs SET status='pending', lease_token=NULL, leased_by=NULL, "
                "updated_at=datetime('now') "
                "WHERE status='running' AND leased_until IS NOT NULL AND leased_until < ?",
                (now,),
            )
            row = self.db.query_one(
                "SELECT * FROM jobs WHERE status='pending' AND next_attempt_at <= ? "
                "ORDER BY id LIMIT 1",
                (now,),
            )
            if row is None:
                self.db.commit()
                return None
            lease = uuid.uuid4().hex
            fence = row["fence_token"] + 1
            self.db.execute(
                "UPDATE jobs SET status='running', lease_token=?, fence_token=?, leased_by=?, "
                "leased_until=?, updated_at=datetime('now') WHERE id=?",
                (lease, fence, worker_id, now + self.LEASE_SECONDS, row["id"]),
            )
            self.db.commit()
            job = dict(row)
            job["lease_token"] = lease
            job["fence_token"] = fence
            return job

    def _fenced_update(self, job_id: int, lease_token: str, fence_token: int,
                       sql: str, params: tuple) -> None:
        """Apply an update only if lease+fence still match; else FencedError."""
        with self.db._lock:
            cur = self.db.execute(
                sql + " AND idempotency_key IN (SELECT idempotency_key FROM jobs WHERE id=? "
                      "AND lease_token=? AND fence_token=?)",
                params + (job_id, lease_token, fence_token),
            )
            if cur.rowcount == 0:
                # distinguish "job gone" from "fence stale"
                row = self.db.query_one("SELECT status, lease_token, fence_token FROM jobs WHERE id=?", (job_id,))
                if row is None:
                    raise FencedError(f"job {job_id} no longer exists")
                raise FencedError(
                    f"409: stale worker — lease/fence mismatch for job {job_id} "
                    f"(current fence={row['fence_token']}, presented={fence_token})"
                )
            self.db.commit()

    # -- completion ----------------------------------------------------------
    def complete(self, job_id: int, lease_token: str, fence_token: int) -> None:
        self._fenced_update(
            job_id, lease_token, fence_token,
            "UPDATE jobs SET status='success', last_error=NULL, lease_token=NULL, leased_by=NULL, "
            "leased_until=NULL, updated_at=datetime('now') WHERE 1=1",
            (),
        )

    def fail(self, job_id: int, lease_token: str, fence_token: int, error: str,
             http_status: Optional[int] = None, retryable: bool = True,
             backoff_s: float = 0.0, hard_block: bool = False) -> str:
        """Record failure. Returns new status.

        Mapping (per spec):
        - hard block (401/403/CAPTCHA markers or fetcher-blocked) → 'blocked'
          (never retried, never repaired)
        - HTTP 404 → 'failed' (permanent, excluded from Repair)
        - other non-retryable → 'dlq'
        - retryable: re-queue with backoff until attempts > max_retries → 'failed'
        """
        with self.db._lock:
            row = self.db.query_one(
                "SELECT attempts, max_retries FROM jobs WHERE id=? AND lease_token=? AND fence_token=?",
                (job_id, lease_token, fence_token),
            )
            if row is None:
                raise FencedError(f"409: stale worker on job {job_id}")
            attempts = row["attempts"] + 1
            if hard_block or not retryable:
                if hard_block or http_status in (401, 403) or "blocked" in error.lower():
                    status = "blocked"
                elif http_status == 404:
                    status = "failed"
                else:
                    status = "dlq"
                self.db.execute(
                    "UPDATE jobs SET status=?, attempts=?, last_error=?, http_status=?, "
                    "lease_token=NULL, leased_by=NULL, leased_until=NULL, updated_at=datetime('now') "
                    "WHERE id=?",
                    (status, attempts, error, http_status, job_id),
                )
                self.db.commit()
                return status
            if attempts > row["max_retries"]:
                self.db.execute(
                    "UPDATE jobs SET status='failed', attempts=?, last_error=?, http_status=?, "
                    "lease_token=NULL, leased_by=NULL, leased_until=NULL, updated_at=datetime('now') "
                    "WHERE id=?",
                    (attempts, error, http_status, job_id),
                )
                self.db.commit()
                return "failed"
            self.db.execute(
                "UPDATE jobs SET status='pending', attempts=?, last_error=?, http_status=?, "
                "next_attempt_at=?, lease_token=NULL, leased_by=NULL, leased_until=NULL, "
                "updated_at=datetime('now') WHERE id=?",
                (attempts, error, http_status, time.time() + backoff_s, job_id),
            )
            self.db.commit()
            return "pending"

    def mark_dlq(self, job_id: int, lease_token: str, fence_token: int,
                 reason: str, detail: str, raw_id: Optional[int] = None) -> None:
        self.db.execute(
            "INSERT INTO dlq(job_id, url, reason, detail, raw_id, created_at) "
            "SELECT id, url, ?, ?, ?, ? FROM jobs WHERE id=?",
            (reason, detail, raw_id, time.time(), job_id),
        )
        self._fenced_update(
            job_id, lease_token, fence_token,
            "UPDATE jobs SET status='dlq', last_error=?, lease_token=NULL, leased_by=NULL, "
            "leased_until=NULL, updated_at=datetime('now') WHERE 1=1",
            (reason,),
        )

    def cancel_pending(self, run_id: Optional[str] = None) -> int:
        """Stop & Drain step 1: cancel everything still queued."""
        sql = "UPDATE jobs SET status='cancelled', updated_at=datetime('now') WHERE status IN ('pending')"
        params: tuple = ()
        if run_id:
            sql += " AND run_id=?"
            params = (run_id,)
        with self.db._lock:
            cur = self.db.execute(sql, params)
            self.db.commit()
            return cur.rowcount

    def repair_failed(self, run_id: Optional[str] = None) -> int:
        """Re-queue failed jobs EXCEPT blocked and 404s. Returns count."""
        sql = (
            "UPDATE jobs SET status='pending', attempts=0, last_error=NULL, next_attempt_at=0, "
            "lease_token=NULL, leased_by=NULL, updated_at=datetime('now') "
            "WHERE status='failed' AND COALESCE(http_status,0) <> 404 "
            "AND lower(COALESCE(last_error,'')) NOT LIKE '%blocked%'"
        )
        params: tuple = ()
        if run_id:
            sql += " AND run_id=?"
            params = (run_id,)
        with self.db._lock:
            cur = self.db.execute(sql, params)
            self.db.commit()
            return cur.rowcount

    def counts(self, run_id: Optional[str] = None) -> dict:
        where = ""
        params: tuple = ()
        if run_id:
            where = " WHERE run_id=?"
            params = (run_id,)
        rows = self.db.query_all(f"SELECT status, COUNT(*) AS n FROM jobs{where} GROUP BY status", params)
        out = {r["status"]: r["n"] for r in rows}
        s = out.get("success", 0)
        f = out.get("failed", 0) + out.get("dlq", 0)
        b = out.get("blocked", 0)
        denom = s + f + b
        out["success_rate"] = round(s / denom, 4) if denom else None
        return out

    def list_jobs(self, status: Optional[str] = None, source_url: Optional[str] = None,
                  limit: int = 200) -> list[dict]:
        sql = "SELECT * FROM jobs WHERE 1=1"
        params: list = []
        if status:
            sql += " AND status=?"
            params.append(status)
        if source_url:
            sql += " AND source_url LIKE ?"
            params.append(f"%{source_url}%")
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.db.query_all(sql, tuple(params))]