"""Social + video connectors: HONEST stubs (spec 3.2 / compliance rules).

X and Facebook have no public anonymous API and strong anti-bot walls.
This module does NOT attempt CAPTCHA/paywall/login bypass - that is explicitly
forbidden by the project compliance rules. Instead:

- probe() reports the honest state (unsupported / needs_credentials).
- The worker marks such sources `blocked` or `needs_credentials` and never
  retries in a loop.
- YouTube gets a minimal honest path: public RSS feeds (https://www.youtube.com/
  feeds/videos.xml?channel_id=...) are Tier-1 and fully supported via the RSS
  connector; watch-page scraping is out of scope without an official API key.
"""

from __future__ import annotations

from ..core.contracts import Content, Source
from .base import Connector, DiscoverResult, FetchResult, ProbeResult, register_connector


class _HonestUnsupported(Connector):
    """Base for sources we will not scrape without credentials/official APIs."""

    _reason = "unsupported: no public anonymous access; anti-bot bypass forbidden"

    def probe(self, source: Source) -> ProbeResult:
        return ProbeResult(ok=False, detail=self._reason)

    def discover(self, source: Source, cursor: str | None) -> DiscoverResult:
        raise NotImplementedError(self._reason)

    def fetch(self, source: Source, item_ref: str | None) -> FetchResult:
        raise NotImplementedError(self._reason)

    def normalize(self, source: Source, payload: FetchResult) -> Content:
        raise NotImplementedError(self._reason)


@register_connector
class XConnector(_HonestUnsupported):
    source_type = "x"
    _reason = (
        "unsupported: X requires authentication and enforces anti-bot walls; "
        "use the official X API with credential_ref=file:X_BEARER_TOKEN when available"
    )


@register_connector
class FacebookConnector(_HonestUnsupported):
    source_type = "facebook"
    _reason = (
        "unsupported: Facebook page/group scraping violates platform ToS without "
        "Graph API access; use credential_ref=file:FB_APP_TOKEN for official API ingestion"
    )


@register_connector
class YoutubeConnector(Connector):
    """YouTube: supported ONLY via public channel RSS feeds (Tier 1).

    Register a source with url=https://www.youtube.com/feeds/videos.xml?channel_id=UC...
    and source_type=rss; this class exists for explicit routing honesty when a
    source is typed `youtube` but points at a watch page instead of the feed.
    """

    source_type = "youtube"

    def probe(self, source: Source) -> ProbeResult:
        if "feeds/videos.xml" in source.url:
            return ProbeResult(ok=True, detail="public channel RSS feed - supported")
        return ProbeResult(
            ok=False,
            detail="unsupported: watch-page scraping not permitted; register the channel RSS feed instead",
        )

    def discover(self, source: Source, cursor: str | None) -> DiscoverResult:
        raise NotImplementedError("use source_type=rss with the channel feed URL")

    def fetch(self, source: Source, item_ref: str | None) -> FetchResult:
        raise NotImplementedError("use source_type=rss with the channel feed URL")

    def normalize(self, source: Source, payload: FetchResult) -> Content:
        raise NotImplementedError("use source_type=rss with the channel feed URL")
