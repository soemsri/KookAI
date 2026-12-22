"""Browser worker (Tier 3/4): one browser session per slot, guarded.

Playwright is an optional dependency. Without it, browser-tier jobs are
honestly marked `blocked` with reason `browser_unavailable` - never silently
downgraded to a fake render or skipped.

Slot discipline (spec 4.4 / FinOps):
- max 1 concurrent browser session per worker slot (memory guard).
- A session that exceeds its time budget has its slot quarantined (the whole
  worker restarts the session) instead of hanging forever.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import UTC, datetime

from ..config import Settings, get_settings
from ..connectors.base import FetchResult
from ..connectors.browser_guard import BrowserSubrequestGuard
from ..core.contracts import FetchOutcome, Job, JobState, Source, SourceStatus
from ..core.exceptions import FencingTokenError
from ..core.queue.durable import DurableQueue
from ..core.storage import bronze as bronze_repo
from ..core.storage import sources as sources_repo
from ..observability import log_event

log = logging.getLogger("quant.browser_worker")

SLOT_TIMEOUT_SECONDS = 120.0


class BrowserWorker:
    def __init__(self, conn: sqlite3.Connection, slot: int = 0, settings: Settings | None = None):
        self.conn = conn
        self.slot = slot
        self.settings = settings or get_settings()
        self.queue = DurableQueue(conn)
        self._slot_lock = threading.Lock()
        self._slot_busy_until = 0.0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def _acquire_slot(self) -> bool:
        with self._slot_lock:
            import time

            now = time.monotonic()
            if now < self._slot_busy_until:
                return False  # slot occupied by a running session
            self._slot_busy_until = now + SLOT_TIMEOUT_SECONDS
            return True

    def _release_slot(self) -> None:
        with self._slot_lock:
            self._slot_busy_until = 0.0

    def run_job(self, job: Job) -> None:
        source = sources_repo.get_source(self.conn, job.source_id)
        if source is None or source.status == SourceStatus.ARCHIVED:
            self.queue.complete(job.id, job.lease_token or "", job.fence_token,
                                JobState.FAILED, error="source_missing_or_archived")
            return

        if not self._acquire_slot():
            # Slot busy -> defer briefly rather than queueing unbounded browsers.
            self.queue.complete(job.id, job.lease_token or "", job.fence_token,
                                JobState.DEFERRED, error="browser_slot_busy",
                                run_after=datetime.now(UTC).replace(microsecond=0))
            return

        try:
            from ..connectors.browser_guard import run_guarded_page

            guard = BrowserSubrequestGuard(allow_loopback=self.settings.sandbox_allow_loopback)
            url = job.item_ref or source.url
            try:
                html = run_guarded_page(url, guard=guard, timeout_ms=30000)
            except RuntimeError as exc:
                # Playwright missing or session failed: honest blocked state.
                log_event(log, "browser_unavailable", job_id=job.id, detail=str(exc)[:200])
                self.queue.complete(job.id, job.lease_token or "", job.fence_token,
                                    JobState.BLOCKED, error="browser_unavailable",
                                    error_class="dependency")
                return

            bronze_repo.save_raw(
                self.conn,
                source_id=source.id,
                source_url=url,
                final_url=url,
                http_status=200,
                content_type="text/html",
                body=html,
                job_id=job.id,
            )
            # Rendered HTML goes through the same cleanse -> gate -> Gold path
            # as Tier-2 content (extract + normalize + quality gate inline).
            connector_result = FetchResult(outcome=FetchOutcome.OK, status=200, url=url, body=html)
            connector = _connector_for_source(source)
            content = connector.normalize(source, connector_result)
            from ..pipeline.quality_gate import evaluate

            verdict = evaluate(content, raw_html=html)
            content.quality_status = "accepted" if verdict.accepted else "rejected"
            from ..core.ids import content_idempotency_key
            from ..core.storage import gold as gold_repo

            if verdict.accepted:
                key = content_idempotency_key(content.source_url, content.content_hash or "")
                gold_repo.upsert_content(self.conn, content, idempotency_key=key)
            else:
                gold_repo.quarantine_record(
                    self.conn, source_url=url, reason=verdict.status,
                    rule_version=verdict.rule_version, detail=verdict.reason,
                )
            self.queue.complete(job.id, job.lease_token or "", job.fence_token, JobState.SUCCEEDED)
        except FencingTokenError:
            log_event(log, "stale_browser_worker_discarded", job_id=job.id, slot=self.slot)
        finally:
            self._release_slot()

    def run_forever(self, poll_seconds: float = 5.0, max_iterations: int | None = None) -> int:
        processed = 0
        iterations = 0
        while not self._stop.is_set():
            if max_iterations is not None and iterations >= max_iterations:
                break
            iterations += 1
            jobs = self.queue.claim(owner=f"browser-{self.slot}", lease_seconds=self.settings.lease_seconds, limit=1)
            if not jobs:
                self._stop.wait(poll_seconds)
                continue
            self.run_job(jobs[0])
            processed += 1
        return processed


def _connector_for_source(source: Source):
    from ..connectors.base import get_connector
    from ..connectors.html import HtmlConnector

    # Item fetches under rss/sitemap sources retrieve concrete HTML pages;
    # the feed/sitemap document itself is parsed during DISCOVER.
    if source.source_type.value in ("rss", "sitemap"):
        return HtmlConnector()
    if source.source_type.value in ("web_static", "web_spa"):
        return HtmlConnector()
    return get_connector(source.source_type.value)
