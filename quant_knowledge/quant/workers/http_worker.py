"""HTTP worker: claim -> fetch -> Bronze -> cleanse -> quality gate -> Gold.

Crash-resilience contract (spec 4.2):
- claim() commits BEFORE any network I/O.
- A heartbeat thread extends the lease every lease/3 seconds while working.
- complete() validates lease_token AND fence_token; a stale worker raises
  FencingTokenError and its result is discarded (HTTP 409 at the API layer).
- Retryable outcomes defer with exponential backoff + jitter; blocked outcomes
  (403/CAPTCHA/paywall) never retry automatically.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import UTC, datetime, timedelta

from ..config import Settings, get_settings
from ..connectors.base import FetchResult
from ..connectors.html import HtmlConnector
from ..connectors.http_client import SafeHttpClient
from ..connectors.rss import RssConnector
from ..connectors.social import (  # noqa: F401 (registry side effects)
    FacebookConnector,
    XConnector,
    YoutubeConnector,
)
from ..core.contracts import FetchOutcome, Job, JobKind, JobState, Source, SourceStatus
from ..core.errors import backoff_delay
from ..core.exceptions import FencingTokenError
from ..core.ids import content_idempotency_key, new_id
from ..core.queue.durable import DurableQueue
from ..core.storage import bronze as bronze_repo
from ..core.storage import gold as gold_repo
from ..core.storage import sources as sources_repo
from ..observability import log_event, record_metric
from ..pipeline.quality_gate import RULE_VERSION, evaluate

log = logging.getLogger("quant.worker")

HEARTBEAT_INTERVAL_SECONDS = 10.0


class HttpWorker:
    def __init__(
        self,
        conn: sqlite3.Connection,
        owner: str | None = None,
        client: SafeHttpClient | None = None,
        settings: Settings | None = None,
    ):
        self.conn = conn
        self.settings = settings or get_settings()
        self.owner = owner or f"worker-{new_id('w')}"
        self.queue = DurableQueue(conn)
        self.client = client or SafeHttpClient(settings=self.settings)
        self._stop = threading.Event()
        self._heartbeat_stop: threading.Event | None = None

    # --- lifecycle ------------------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def run_forever(self, poll_seconds: float = 2.0, max_iterations: int | None = None) -> int:
        """Main loop. Returns number of jobs processed."""
        processed = 0
        iterations = 0
        while not self._stop.is_set():
            if iterations is not None and max_iterations is not None and iterations >= max_iterations:
                break
            iterations += 1
            jobs = self.queue.claim(
                owner=self.owner,
                lease_seconds=self.settings.lease_seconds,
                limit=1,
            )
            if not jobs:
                self._stop.wait(poll_seconds)
                continue
            self._process_with_heartbeat(jobs[0])
            processed += 1
        return processed

    # --- heartbeat --------------------------------------------------------------------

    def _start_heartbeat(self, job: Job) -> threading.Event:
        stop = threading.Event()
        self._heartbeat_stop = stop

        def beat():
            interval = max(1.0, self.settings.lease_seconds / 3.0)
            while not stop.wait(interval):
                try:
                    self.queue.heartbeat(job.id, job.lease_token or "")
                except FencingTokenError:
                    log_event(log, "heartbeat_fenced", job_id=job.id)
                    stop.set()
                    return

        t = threading.Thread(target=beat, daemon=True)
        t.start()
        return stop

    def _stop_heartbeat(self, stop: threading.Event | None) -> None:
        if stop is not None:
            stop.set()

    # --- job processing -----------------------------------------------------------------

    def _process_with_heartbeat(self, job: Job) -> None:
        hb = self._start_heartbeat(job)
        try:
            self._process(job)
        except FencingTokenError:
            # Stale worker: another lease holder owns this job now. Drop result.
            log_event(log, "stale_worker_discarded", job_id=job.id, owner=self.owner)
            return
        finally:
            self._stop_heartbeat(hb)

    def _process(self, job: Job) -> None:
        source = sources_repo.get_source(self.conn, job.source_id)
        if source is None or source.status == SourceStatus.ARCHIVED:
            self._complete(job, JobState.FAILED, error="source_missing_or_archived", error_class="config")
            return

        if job.kind == JobKind.DISCOVER:
            self._handle_discover(job, source)
        else:
            self._handle_fetch(job, source)

    # --- discover ------------------------------------------------------------------------

    def _handle_discover(self, job: Job, source: Source) -> None:
        """Enqueue per-item FETCH jobs durably BEFORE advancing the cursor."""
        url = job.item_ref or source.url
        result = self.client.get(url, etag=source_etag(self.conn, source.id))
        if result.outcome == FetchOutcome.NOT_MODIFIED:
            self._complete(job, JobState.NOT_MODIFIED)
            return
        if result.outcome != FetchOutcome.OK or not result.body:
            self._defer_or_fail(job, result, url)
            return

        bronze_repo.save_raw(
            self.conn,
            source_id=source.id,
            source_url=url,
            final_url=result.url,
            http_status=result.status,
            content_type=result.headers.get("content-type"),
            body=result.body,
            etag=result.headers.get("etag"),
            last_modified=result.headers.get("last-modified"),
            job_id=job.id,
        )

        item_refs: list[str] = []
        ctype = (result.headers.get("content-type") or "").lower()
        kind = source.url_kind.value
        # RSS/Atom feeds and sitemaps are both XML — route by declared kind and
        # feed-specific content types, never by a bare "xml" substring (an
        # application/rss+xml document is a FEED, not a sitemap).
        is_feed = kind == "feed" or "rss+xml" in ctype or "atom+xml" in ctype
        is_sitemap = kind == "sitemap" or (
            not is_feed and (url.endswith(".xml") or "xml" in ctype)
        )
        if is_sitemap:
            try:
                item_refs = RssConnector.parse_sitemap(result.body, result.url)
            except Exception as exc:  # noqa: BLE001
                self._complete(job, JobState.FAILED, error=f"sitemap_parse:{type(exc).__name__}", error_class="parse")
                return
        else:
            try:
                entries = RssConnector.parse_feed(result.body, result.url)
                item_refs = [e["url"] for e in entries if e["url"]]
            except Exception as exc:  # noqa: BLE001
                self._complete(job, JobState.FAILED, error=f"feed_parse:{type(exc).__name__}", error_class="parse")
                return

        if not item_refs:
            item_refs = HtmlConnector.discover_from_listing(result.body, result.url)

        enqueued = 0
        for ref in item_refs:
            key = content_idempotency_key(ref, _stable_hash(ref))
            _, created = self.queue.enqueue(
                queue_name=job.queue_name,
                kind=JobKind.FETCH,
                source_id=source.id,
                item_ref=ref,
                idempotency_key=key,
            )
            enqueued += int(created)

        # Cursor advances ONLY after all item jobs are durable.
        sources_repo.set_source_cursor(self.conn, source.id, item_refs[-1] if item_refs else None)
        sources_repo.update_source_etag(
            self.conn, source.id, result.headers.get("etag"), result.headers.get("last-modified")
        )
        log_event(log, "discovery_done", job_id=job.id, source_id=source.id, items=len(item_refs), enqueued=enqueued)
        self._complete(job, JobState.SUCCEEDED)

    # --- fetch ----------------------------------------------------------------------------

    def _handle_fetch(self, job: Job, source: Source) -> None:
        url = job.item_ref or source.url
        result = self.client.get(url)
        if result.outcome == FetchOutcome.NOT_MODIFIED:
            self._complete(job, JobState.NOT_MODIFIED)
            return
        if result.outcome != FetchOutcome.OK or not result.body:
            self._defer_or_fail(job, result, url)
            return

        bronze_repo.save_raw(
            self.conn,
            source_id=source.id,
            source_url=url,
            final_url=result.url,
            http_status=result.status,
            content_type=result.headers.get("content-type"),
            body=result.body,
            job_id=job.id,
        )

        connector = _connector_for(source)
        try:
            content = connector.normalize(source, result)
        except Exception as exc:  # noqa: BLE001
            self._complete(job, JobState.FAILED, error=f"normalize:{type(exc).__name__}", error_class="extract")
            return

        verdict = evaluate(content, raw_html=result.body)
        content.quality_status = "accepted" if verdict.accepted else "rejected"

        if not verdict.accepted:
            gold_repo.quarantine_record(
                self.conn,
                source_url=url,
                reason=verdict.status,
                rule_version=verdict.rule_version,
                detail=verdict.reason,
                payload={"title": content.title, "warnings": content.warnings},
            )
            log_event(log, "quality_gate_rejected", job_id=job.id, source_url=url,
                      reason=verdict.status, rule_version=verdict.rule_version)
            record_metric(self.conn, "quality_gate.rejected", 1, {"reason": verdict.status})
            # Rejected content still completes the job (it was processed, not failed).
            self._complete(job, JobState.SUCCEEDED)
            return

        content.id = content.id or new_id("cnt")
        idem_key = content_idempotency_key(content.source_url, content.content_hash or "")
        try:
            action = gold_repo.upsert_content(self.conn, content, idempotency_key=idem_key)
        except gold_repo.AliasConflictError as exc:
            log_event(log, "alias_conflict", job_id=job.id, detail=str(exc))
            gold_repo.quarantine_record(
                self.conn, source_url=url, reason="identity_mismatch",
                rule_version=RULE_VERSION, detail=str(exc),
            )
            self._complete(job, JobState.SUCCEEDED)
            return

        record_metric(self.conn, "content.upserted", 1, {"action": action})
        log_event(log, "content_ingested", job_id=job.id, source_url=url, action=action,
                  extraction=content.extraction_method)
        self._complete(job, JobState.SUCCEEDED)

    # --- outcome helpers -------------------------------------------------------------------

    def _defer_or_fail(self, job: Job, result: FetchResult, url: str) -> None:
        if result.outcome == FetchOutcome.BLOCKED:
            log_event(log, "job_blocked", job_id=job.id, source_url=url, reason=result.reason)
            record_metric(self.conn, "job.blocked", 1, {"reason": result.reason})
            self._complete(job, JobState.BLOCKED, error=result.reason, error_class="blocked")
            return
        if result.outcome == FetchOutcome.NOT_FOUND:
            self._complete(job, JobState.FAILED, error="not_found", error_class="http_404")
            return
        if result.outcome == FetchOutcome.GONE:
            self._complete(job, JobState.FAILED, error="gone", error_class="http_410")
            return
        # RETRYABLE / anything else -> defer with backoff, or fail at max attempts.
        if job.attempts >= job.max_attempts:
            self._complete(job, JobState.FAILED, error=result.reason or "exhausted", error_class="retries_exhausted")
            return
        delay = backoff_delay(job.attempts)
        run_after = datetime.now(UTC) + timedelta(seconds=delay)
        log_event(log, "job_deferred", job_id=job.id, attempt=job.attempts, delay_s=round(delay, 1),
                  reason=result.reason)
        self._complete(job, JobState.DEFERRED, error=result.reason, error_class="retryable", run_after=run_after)

    def _complete(self, job: Job, state: JobState, *, error: str | None = None,
                  error_class: str | None = None, run_after: datetime | None = None) -> None:
        self.queue.complete(
            job.id, job.lease_token or "", job.fence_token, state,
            error=error, error_class=error_class, run_after=run_after,
        )
        record_metric(self.conn, f"job.{state.value}", 1)


def _connector_for(source: Source):
    from ..connectors.base import get_connector

    # Item fetches under rss/sitemap sources retrieve concrete HTML pages;
    # the feed/sitemap document itself is parsed during DISCOVER.
    # (RssConnector.normalize on a sitemap source would emit an empty stub.)
    if source.source_type.value in ("rss", "sitemap", "web_static", "web_spa"):
        return HtmlConnector()
    return get_connector(source.source_type.value)


def source_etag(conn: sqlite3.Connection, source_id: str) -> str | None:
    row = conn.execute("SELECT etag FROM sources WHERE id = ?", (source_id,)).fetchone()
    return row["etag"] if row else None


def _stable_hash(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    """Entry point: `python -m quant.workers.http_worker`."""
    from ..core.storage import db

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    settings = get_settings(reload=True)
    settings.ensure_dirs()
    conn = db.connect(settings.db_path)
    worker = HttpWorker(conn, settings=settings)
    log.info("http_worker started owner=%s db=%s", worker.owner, settings.db_path)
    try:
        worker.run_forever(poll_seconds=2.0)
    except KeyboardInterrupt:
        worker.stop()
        log.info("http_worker stopping")


if __name__ == "__main__":
    main()
