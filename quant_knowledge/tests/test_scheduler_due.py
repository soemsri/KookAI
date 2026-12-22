"""Scheduler due-source logic (regression).

Bug this pins: `due_sources()` used `updated_at` as the last-run proxy, but
`updated_at` is also set at registration time — so a freshly registered
active source was "not due" for a full interval and never crawled. A source
with no discovery cursor has never been crawled and must be due immediately.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from quant.core.contracts import Source, SourceStatus, SourceType, UrlKind
from quant.core.storage import sources as sources_repo
from quant.workers.scheduler import Scheduler


def _make_source(url: str) -> Source:
    return Source(
        id="src_due_test",
        url=url,
        source_type=SourceType.RSS,
        url_kind=UrlKind.FEED,
        schedule="daily",
        status=SourceStatus.ACTIVE,
    )


def test_new_source_without_cursor_is_due(conn):
    sources_repo.upsert_source(conn, _make_source("https://example.com/feed.xml"))
    sched = Scheduler(conn)
    due = sched.due_sources()
    assert [s.url for s in due] == ["https://example.com/feed.xml"]


def test_crawled_source_not_due_within_interval(conn):
    sources_repo.upsert_source(conn, _make_source("https://example.com/feed.xml"))
    sources_repo.set_source_cursor(conn, "src_due_test", "cursor-1")
    sched = Scheduler(conn)
    assert sched.due_sources() == []


def test_crawled_source_due_after_interval(conn):
    sources_repo.upsert_source(conn, _make_source("https://example.com/feed.xml"))
    sources_repo.set_source_cursor(conn, "src_due_test", "cursor-1")
    # Backdate updated_at beyond the daily interval.
    with conn:
        conn.execute(
            "UPDATE sources SET updated_at = ? WHERE id = 'src_due_test'",
            ((datetime.now(UTC) - timedelta(days=2)).isoformat(),),
        )
    sched = Scheduler(conn)
    assert [s.url for s in sched.due_sources()] == ["https://example.com/feed.xml"]


def test_control_state_persists_across_instances(conn):
    """Control state lives in the shared DB so the API process can steer the
    scheduler process (they are separate OS processes in production)."""
    sources_repo.upsert_source(conn, _make_source("https://example.com/feed.xml"))
    sched_a = Scheduler(conn)
    sched_a.pause()
    # A second instance (the running scheduler process) sees the pause and
    # enqueues nothing even though the source is due.
    sched_b = Scheduler(conn)
    assert sched_b.control == "pause"
    assert sched_b.run_discovery_pass() == 0
    sched_b.play()
    assert Scheduler(conn).control == "play"
    assert sched_b.run_discovery_pass() == 1
