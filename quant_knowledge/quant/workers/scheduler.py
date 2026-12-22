"""Scheduler / control plane (spec 4.6).

Controls: Play | Pause | Stop&Drain | Repair Failed.
- Play: scheduler runs, due active sources enqueue DISCOVER jobs.
- Pause: no new claims; running jobs finish; no new discovery enqueues.
- Stop&Drain: no new claims AND no new enqueues; running jobs drain to
  completion, then the system is idle (nothing requeued).
- Repair Failed: super-admin; only `failed` jobs may return to `queued`.

Discovery ordering rule (spec 4.3): a source's DISCOVER job is durably
enqueued BEFORE its cursor advances, so a crash between steps loses nothing.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum

from ..config import get_settings
from ..core.contracts import JobKind, JobState, Source, SourceStatus
from ..core.ids import job_idempotency_key
from ..core.queue.durable import DurableQueue
from ..core.storage import sources as sources_repo
from ..observability import log_event

log = logging.getLogger("quant.scheduler")

CONTROL_META_KEY = "control"


class ControlState(str, Enum):
    PLAY = "play"
    PAUSE = "pause"
    STOP_DRAIN = "stop_drain"


def _read_control(conn: sqlite3.Connection) -> str:
    """Control state lives in the shared DB so API and scheduler processes agree."""
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key = ?", (CONTROL_META_KEY,)
    ).fetchone()
    if row is None or row["value"] not in {s.value for s in ControlState}:
        return ControlState.PLAY.value
    return row["value"]


def _write_control(conn: sqlite3.Connection, state: str) -> None:
    with conn:
        conn.execute(
            """INSERT INTO schema_meta (key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (CONTROL_META_KEY, state),
        )


@dataclass
class SchedulerStatus:
    control: str
    active_sources: int
    queued_jobs: int
    running_jobs: int


class Scheduler:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.queue = DurableQueue(conn)
        self.settings = get_settings()
        self._control = ControlState(_read_control(conn))

    # --- control ------------------------------------------------------------------

    @property
    def control(self) -> str:
        return self._control.value

    def play(self) -> None:
        self._control = ControlState.PLAY
        _write_control(self.conn, self._control.value)
        log_event(log, "scheduler_control", control="play")

    def pause(self) -> None:
        self._control = ControlState.PAUSE
        _write_control(self.conn, self._control.value)
        log_event(log, "scheduler_control", control="pause")

    def stop_and_drain(self) -> None:
        self._control = ControlState.STOP_DRAIN
        _write_control(self.conn, self._control.value)
        log_event(log, "scheduler_control", control="stop_drain")

    def repair_failed(self, job_ids: list[str]) -> list[str]:
        repaired = self.queue.repair_failed(job_ids)
        log_event(log, "scheduler_repair_failed", requested=len(job_ids), repaired=len(repaired))
        return [j.id for j in repaired]

    def status(self) -> SchedulerStatus:
        counts = self.queue.counts_by_state()
        active = len(sources_repo.list_sources(self.conn, status=SourceStatus.ACTIVE.value))
        return SchedulerStatus(
            control=self._control.value,
            active_sources=active,
            queued_jobs=counts.get(JobState.QUEUED.value, 0),
            running_jobs=counts.get(JobState.RUNNING.value, 0),
        )

    # --- discovery ------------------------------------------------------------------

    def due_sources(self) -> list[Source]:
        """Active sources whose schedule is due (simple interval on `schedule`).

        `schedule` values understood: 'daily', 'hourly', or a positive integer
        number of minutes. Unknown values default to daily.

        A source with no discovery cursor has never been crawled, so it is due
        immediately regardless of `updated_at` (which is set at registration
        time and would otherwise defer a new source for a full interval).
        """
        out: list[Source] = []
        now = datetime.now(UTC)
        for src in sources_repo.list_sources(self.conn, status=SourceStatus.ACTIVE.value):
            if sources_repo.get_source_cursor(self.conn, src.id) is None:
                out.append(src)
                continue
            interval = self._interval(src.schedule)
            last = src.updated_at
            if last is None or (now - last) >= interval:
                out.append(src)
        return out

    @staticmethod
    def _interval(schedule: str) -> timedelta:
        s = (schedule or "daily").strip().lower()
        if s == "hourly":
            return timedelta(hours=1)
        if s.isdigit():
            return timedelta(minutes=int(s))
        return timedelta(days=1)

    def enqueue_discovery(self, source: Source, queue_name: str = "daily") -> int:
        """Durably enqueue a DISCOVER job for a source. Idempotent per day-bucket."""
        key = job_idempotency_key(source.url, queue_name, datetime.now(UTC))
        _, created = self.queue.enqueue(
            queue_name=queue_name,
            kind=JobKind.DISCOVER,
            source_id=source.id,
            item_ref=source.url,
            idempotency_key=key,
        )
        if created:
            log_event(log, "job_enqueued", kind="discover", source_id=source.id, queue=queue_name)
        return 1 if created else 0

    def run_discovery_pass(self) -> int:
        """One scheduler tick: enqueue discovery for all due sources (respecting control)."""
        # Re-read from the shared DB so control changes made via the API take
        # effect in this (possibly long-running) process.
        self._control = ControlState(_read_control(self.conn))
        if self._control != ControlState.PLAY:
            return 0
        enqueued = 0
        for src in self.due_sources():
            enqueued += self.enqueue_discovery(src)
        # Lease recovery keeps the queue healthy even if a worker died.
        recovered = self.queue.recover_expired()
        if recovered:
            log_event(log, "lease_recovery", count=len(recovered))
        return enqueued


def main(tick_seconds: float = 15.0) -> None:
    """Entry point: `python -m quant.workers.scheduler`."""
    from ..core.storage import db

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    settings = get_settings(reload=True)
    settings.ensure_dirs()
    conn = db.connect(settings.db_path)
    sched = Scheduler(conn)
    log.info("scheduler started db=%s control=%s", settings.db_path, sched.control)
    try:
        while True:
            enqueued = sched.run_discovery_pass()
            if enqueued:
                log.info("discovery_pass enqueued=%d control=%s", enqueued, sched.control)
            time.sleep(tick_seconds)
    except KeyboardInterrupt:
        log.info("scheduler stopping")


if __name__ == "__main__":
    main()
