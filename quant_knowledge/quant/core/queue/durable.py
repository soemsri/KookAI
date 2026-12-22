"""Crash-resilient durable queue on SQLite WAL (lean mode).

State machine: queued -> running -> succeeded | deferred | failed | blocked | cancelled
              (+ not_modified for 304 fetches)

Lease protocol (spec 4.2):
- claim() atomically flips queued->running, assigns lease_token/lease_owner,
  extends lease_expires_at, and INCREMENTS fence_token. The transaction commits
  BEFORE the worker does any network I/O.
- heartbeat() extends the lease only while the lease_token matches.
- complete()/fail() validate lease_token AND fence_token; a stale worker gets
  FencingTokenError (mapped to HTTP 409 at the API layer) and can never
  overwrite the new lease holder's result.
- recover_expired() requeues jobs whose lease expired (worker died/hung).

Idempotency (spec 4.3): enqueue uses UNIQUE(idempotency_key) + ON CONFLICT
DO NOTHING, so retrying an enqueue 10x creates exactly one job.

Multi-queue isolation (spec 4.4): `daily` jobs are claimed before `backfill`
jobs (priority ordering), so bulk backfill cannot starve daily work.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime, timedelta

from ..contracts import Job, JobKind, JobState
from ..exceptions import FencingTokenError

TERMINAL_STATES = {JobState.SUCCEEDED, JobState.FAILED, JobState.BLOCKED, JobState.CANCELLED, JobState.NOT_MODIFIED}

# Allowed transitions (strict state machine).
TRANSITIONS: dict[JobState, set[JobState]] = {
    JobState.QUEUED: {JobState.RUNNING, JobState.CANCELLED},
    JobState.RUNNING: {
        JobState.SUCCEEDED, JobState.DEFERRED, JobState.FAILED,
        JobState.BLOCKED, JobState.CANCELLED, JobState.QUEUED,  # QUEUED = lease recovery
        JobState.NOT_MODIFIED,
    },
    JobState.DEFERRED: {JobState.RUNNING, JobState.CANCELLED},
    JobState.FAILED: {JobState.QUEUED},  # only via repair-failed (super admin)
    JobState.BLOCKED: {JobState.QUEUED},  # manual re-open after credentials fixed
    JobState.SUCCEEDED: set(),
    JobState.CANCELLED: set(),
    JobState.NOT_MODIFIED: set(),
}


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime | None) -> str | None:
    return dt.astimezone(UTC).isoformat() if dt else None


def _parse(dt_str: str | None) -> datetime | None:
    if not dt_str:
        return None
    dt = datetime.fromisoformat(dt_str)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


class DurableQueue:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # --- enqueue -------------------------------------------------------------

    def enqueue(
        self,
        *,
        queue_name: str = "daily",
        kind: JobKind,
        source_id: str,
        item_ref: str | None = None,
        idempotency_key: str,
        max_attempts: int = 5,
        run_after: datetime | None = None,
        job_id: str | None = None,
    ) -> tuple[Job, bool]:
        """Insert a job. Returns (job, created). Duplicate idempotency_key -> created=False."""
        now = _now()
        job = Job(
            id=job_id or f"job_{uuid.uuid4().hex}",
            queue_name=queue_name,
            kind=kind,
            source_id=source_id,
            item_ref=item_ref,
            idempotency_key=idempotency_key,
            state=JobState.QUEUED,
            max_attempts=max_attempts,
            run_after=run_after,
            created_at=now,
            updated_at=now,
        )
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO jobs (id, queue_name, kind, source_id, item_ref, idempotency_key,
                                     state, attempts, max_attempts, run_after, fence_token,
                                     created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?, 0, ?, ?, 0, ?, ?)
                   ON CONFLICT(idempotency_key) DO NOTHING""",
                (
                    job.id, job.queue_name, job.kind.value, job.source_id, job.item_ref,
                    job.idempotency_key, job.state.value, job.max_attempts,
                    _iso(job.run_after), job.created_at.isoformat(), job.updated_at.isoformat(),
                ),
            )
            if cur.rowcount == 0:
                row = self.conn.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                return row_to_job(row), False
        return job, True

    # --- claim -----------------------------------------------------------------

    def claim(self, owner: str, queues: tuple[str, ...] = ("daily", "backfill"), limit: int = 1, lease_seconds: int = 30) -> list[Job]:
        """Atomically lease up to `limit` due jobs. `daily` has priority over `backfill`.

        Commits BEFORE returning: the caller may now do network I/O safely.
        """
        now = _now()
        claimed: list[Job] = []
        # Order queues by priority: daily first, then backfill.
        for q in sorted(queues, key=lambda name: 0 if name == "daily" else 1):
            if limit <= 0:
                break
            with self.conn:
                rows = self.conn.execute(
                    """SELECT * FROM jobs
                       WHERE queue_name = ? AND state = 'queued'
                         AND (run_after IS NULL OR run_after <= ?)
                       ORDER BY id LIMIT ?""",
                    (q, _iso(now), limit),
                ).fetchall()
                for row in rows:
                    token = uuid.uuid4().hex
                    expires = _iso(now + timedelta(seconds=lease_seconds))
                    cur = self.conn.execute(
                        """UPDATE jobs SET state='running', lease_token=?, lease_owner=?,
                               lease_expires_at=?, fence_token=fence_token+1,
                               attempts=attempts+1, updated_at=?
                           WHERE id=? AND state='queued'""",
                        (token, owner, expires, _iso(now), row["id"]),
                    )
                    if cur.rowcount == 1:
                        fresh = self.conn.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
                        claimed.append(row_to_job(fresh))
                        limit -= 1
        return claimed

    def heartbeat(self, job_id: str, lease_token: str) -> datetime:
        """Extend lease. Stale token -> FencingTokenError."""
        self._locked_job(job_id, lease_token)  # validates lease ownership / fence
        expires = _now() + timedelta(seconds=30)
        with self.conn:
            cur = self.conn.execute(
                "UPDATE jobs SET lease_expires_at=?, updated_at=? WHERE id=? AND lease_token=?",
                (_iso(expires), _iso(_now()), job_id, lease_token),
            )
            if cur.rowcount == 0:
                raise FencingTokenError(job_id, "heartbeat_rejected_stale_lease")
        return expires

    def _locked_job(self, job_id: str, lease_token: str) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise FencingTokenError(job_id, "job_not_found")
        if row["lease_token"] != lease_token:
            raise FencingTokenError(job_id, "lease_token_mismatch")
        return row

    def _check_fence(self, row: sqlite3.Row, lease_token: str, fence_token: int | None) -> None:
        if row["lease_token"] != lease_token:
            raise FencingTokenError(row["id"], "lease_token_mismatch")
        if fence_token is not None and int(row["fence_token"]) != fence_token:
            raise FencingTokenError(row["id"], "fence_token_mismatch")

    # --- completion --------------------------------------------------------------

    def complete(
        self,
        job_id: str,
        lease_token: str,
        fence_token: int,
        state: JobState,
        *,
        error: str | None = None,
        error_class: str | None = None,
        run_after: datetime | None = None,
    ) -> Job:
        """Finalize a job. state must be a legal transition from running.

        `error` is stored as a classification only - never raw upstream bodies.
        """
        if state not in TRANSITIONS[JobState.RUNNING]:
            raise ValueError(f"illegal transition running -> {state.value}")
        row = self._locked_job(job_id, lease_token)
        self._check_fence(row, lease_token, fence_token)
        if row["state"] != JobState.RUNNING.value:
            # Terminal or requeued states are fenced off; only a live lease may complete.
            raise ValueError(f"illegal transition {row['state']} -> {state.value}")
        now = _now()
        with self.conn:
            self.conn.execute(
                """UPDATE jobs SET state=?, last_error=?, error_class=?, run_after=?,
                       lease_token=NULL, lease_owner=NULL, lease_expires_at=NULL, updated_at=?
                   WHERE id=?""",
                (state.value, error, error_class, _iso(run_after), _iso(now), job_id),
            )
        return self.get(job_id)

    def recover_expired(self) -> list[Job]:
        """Requeue jobs whose lease expired (worker died/hung). Fence token is NOT
        reset - the next claim increments it again, so any zombie worker from the
        previous lease is fenced out forever."""
        now = _now()
        rows = self.conn.execute(
            """SELECT * FROM jobs WHERE state='running' AND lease_expires_at IS NOT NULL
               AND lease_expires_at < ?""",
            (_iso(now),),
        ).fetchall()
        recovered = []
        with self.conn:
            for row in rows:
                self.conn.execute(
                    """UPDATE jobs SET state='queued', lease_token=NULL, lease_owner=NULL,
                           lease_expires_at=NULL, updated_at=? WHERE id=?""",
                    (_iso(now), row["id"]),
                )
                recovered.append(row_to_job(row))
        return recovered

    def repair_failed(self, job_ids: list[str]) -> list[Job]:
        """Super-admin action: only jobs in `failed` may go back to `queued`."""
        repaired = []
        with self.conn:
            for job_id in job_ids:
                row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None or row["state"] != JobState.FAILED.value:
                    continue
                self.conn.execute(
                    """UPDATE jobs SET state='queued', last_error=NULL, error_class=NULL,
                           run_after=NULL, updated_at=? WHERE id=?""",
                    (_iso(_now()), job_id),
                )
                repaired.append(row_to_job(row))
        return repaired

    def cancel(self, job_id: str) -> bool:
        row = self.conn.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None or row["state"] in {s.value for s in TERMINAL_STATES}:
            return False
        with self.conn:
            self.conn.execute(
                "UPDATE jobs SET state='cancelled', updated_at=? WHERE id=?", (_iso(_now()), job_id)
            )
        return True

    # --- reads -------------------------------------------------------------------

    def get(self, job_id: str) -> Job:
        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return row_to_job(row)

    def counts_by_state(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT state, COUNT(*) AS n FROM jobs GROUP BY state").fetchall()
        return {r["state"]: r["n"] for r in rows}

    def queue_age_seconds(self, job_id: str) -> float | None:
        row = self.conn.execute("SELECT created_at, state FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        created = _parse(row["created_at"])
        return (_now() - created).total_seconds()


def row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        queue_name=row["queue_name"],
        kind=JobKind(row["kind"]),
        source_id=row["source_id"],
        item_ref=row["item_ref"],
        idempotency_key=row["idempotency_key"],
        state=JobState(row["state"]),
        attempts=row["attempts"],
        max_attempts=row["max_attempts"],
        run_after=_parse(row["run_after"]),
        lease_token=row["lease_token"],
        lease_owner=row["lease_owner"],
        lease_expires_at=_parse(row["lease_expires_at"]),
        fence_token=row["fence_token"],
        last_error=row["last_error"],
        error_class=row["error_class"],
        created_at=_parse(row["created_at"]),
        updated_at=_parse(row["updated_at"]),
    )
