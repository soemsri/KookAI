"""Discovery routing regression.

Bug this pins: _handle_discover routed any XML-ish document (content-type
containing "xml") to parse_sitemap. An application/rss+xml feed has no <loc>
elements, so a real RSS source (hnrss.org/frontpage, observed live) discovered
0 items while the DISCOVER job still "succeeded".
"""

from __future__ import annotations

from conftest import RSS_XML, SITEMAP_XML

from quant.connectors.base import FetchResult
from quant.core.contracts import FetchOutcome, JobKind, Source, SourceStatus, SourceType, UrlKind
from quant.core.ids import content_idempotency_key
from quant.core.queue.durable import DurableQueue
from quant.core.storage import sources as sources_repo
from quant.workers.http_worker import HttpWorker


class StubClient:
    def __init__(self, body: str, ctype: str):
        self.body = body
        self.ctype = ctype

    def get(self, url, etag=None):  # noqa: ANN001
        return FetchResult(
            outcome=FetchOutcome.OK,
            status=200,
            url=url,
            body=self.body,
            headers={"content-type": self.ctype},
        )


def _discover(conn, source, body, ctype):
    queue = DurableQueue(conn)
    _, created = queue.enqueue(
        queue_name="daily",
        kind=JobKind.DISCOVER,
        source_id=source.id,
        item_ref=source.url,
        idempotency_key=content_idempotency_key(source.url, "disc"),
    )
    assert created
    jobs = queue.claim(owner="test", queues=("daily",), limit=1)
    assert len(jobs) == 1
    worker = HttpWorker(conn, owner="test", client=StubClient(body, ctype))
    worker._handle_discover(jobs[0], source)
    return queue


def test_rss_content_type_routes_to_parse_feed(conn):
    source = Source(
        id="src_route_feed",
        url="https://example.com/feed",
        source_type=SourceType.RSS,
        url_kind=UrlKind.FEED,
        status=SourceStatus.ACTIVE,
    )
    sources_repo.upsert_source(conn, source)
    body = RSS_XML.format(port=1)  # link target irrelevant; routing is what's tested
    queue = _discover(conn, source, body, "application/rss+xml; charset=utf-8")
    counts = queue.counts_by_state()
    assert counts.get("queued", 0) >= 1, "feed item should become a FETCH job"


def test_declared_sitemap_source_routes_to_parse_sitemap(conn):
    source = Source(
        id="src_route_sitemap",
        url="https://example.com/sitemap.xml",
        source_type=SourceType.SITEMAP,
        url_kind=UrlKind.SITEMAP,
        status=SourceStatus.ACTIVE,
    )
    sources_repo.upsert_source(conn, source)
    queue = _discover(conn, source, SITEMAP_XML.format(port=1), "application/xml")
    counts = queue.counts_by_state()
    assert counts.get("queued", 0) == 2, "both <loc> URLs should become FETCH jobs"
