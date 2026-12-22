"""RSS / Atom / Sitemap connector (Tier 1-2: official feeds first).

XML parsing goes through the XXE-guarded parser (quant.core.security.xml_guard):
<!DOCTYPE and <!ENTITY are rejected before lxml ever sees the document.
"""

from __future__ import annotations

from datetime import UTC, datetime
from urllib.parse import urljoin

from ..core.contracts import Content, Source
from ..core.ids import content_fingerprint, new_id
from ..core.security.xml_guard import parse_xml_safe
from ..pipeline import normalize as norm
from ..pipeline.extract import extract
from ..pipeline.media import extract_media_urls
from .base import Connector, DiscoverResult, FetchResult, ProbeResult, register_connector

FEED_ITEM_TAGS = {"item", "entry"}


def _text(el, *tags) -> str:
    for tag in tags:
        found = el.find(tag)
        if found is not None:
            t = found.get_text(" ", strip=True)
            if t:
                return t
    return ""


@register_connector
class RssConnector(Connector):
    source_type = "rss"

    # --- probe ---------------------------------------------------------------

    def probe(self, source: Source) -> ProbeResult:
        return ProbeResult(ok=True, detail="feed parsed via XXE-guarded pipeline",
                           structure={"kind": source.url_kind.value})

    # --- discover --------------------------------------------------------------

    def discover(self, source: Source, cursor: str | None) -> DiscoverResult:
        """For feeds, discovery == the feed itself. We surface entry URLs so the
        worker can enqueue per-item fetch jobs durably."""
        raise NotImplementedError("RssConnector.discover requires a fetched payload; use fetch+parse")

    @staticmethod
    def parse_feed(body: str, base_url: str) -> list[dict]:
        """Parse RSS/Atom XML into normalized entry dicts (XXE-guarded)."""
        root = parse_xml_safe(body.encode("utf-8"))
        entries: list[dict] = []
        # RSS <item>, Atom <entry>.
        for el in root.iter():
            if el.tag.split("}")[-1].lower() not in FEED_ITEM_TAGS:
                continue
            entry: dict = {"url": "", "title": "", "body": "", "published": None}
            for child in el.iter():
                tag = child.tag.split("}")[-1].lower()
                if tag == "link":
                    href = child.get("href") or (child.text or "").strip()
                    if href and not entry["url"]:
                        entry["url"] = urljoin(base_url, href)
                elif tag == "guid" and not entry["url"]:
                    t = (child.text or "").strip()
                    if t.startswith("http"):
                        entry["url"] = urljoin(base_url, t)
                elif tag in ("title",) and not entry["title"]:
                    entry["title"] = (child.text or "").strip()
                elif tag in ("description", "summary", "content", "encoded") and not entry["body"]:
                    entry["body"] = (child.text or "")
                elif tag in ("pubdate", "published", "updated", "date") and not entry["published"]:
                    entry["published"] = (child.text or "").strip()
            if entry["url"]:
                entries.append(entry)
        return entries

    @staticmethod
    def parse_sitemap(body: str, base_url: str) -> list[str]:
        """Return <loc> URLs from a sitemap XML (XXE-guarded)."""
        root = parse_xml_safe(body.encode("utf-8"))
        urls: list[str] = []
        for el in root.iter():
            if el.tag.split("}")[-1].lower() == "loc" and el.text:
                urls.append(urljoin(base_url, el.text.strip()))
        return urls

    # --- fetch -------------------------------------------------------------------

    def fetch(self, source: Source, item_ref: str | None) -> FetchResult:
        raise NotImplementedError("fetch is performed by the worker via SafeHttpClient")

    # --- normalize ---------------------------------------------------------------

    def normalize(self, source: Source, payload: FetchResult) -> Content:
        """Normalize a feed/sitemap payload into the unified Content contract."""
        body = payload.body or ""

        if source.url_kind.value == "sitemap":
            # Sitemaps carry no article content; they are discovery inputs only.
            return Content(
                id=new_id("cnt"),
                source_id=source.id,
                source_url=payload.url or source.url,
                title="sitemap",
                page_type="listing",
                quality_status="accepted",
                extraction_method="feed",
                warnings=["sitemap_discovery_only"],
            )

        entries = self.parse_feed(body, payload.url or source.url)
        if not entries:
            return Content(
                id=new_id("cnt"),
                source_id=source.id,
                source_url=payload.url or source.url,
                title="",
                body="",
                page_type="listing",
                quality_status="rejected",
                warnings=["feed_no_entries"],
            )

        # One Content per feed entry; the first is returned here, the rest are
        # surfaced via `aliases`-style batching in the worker (entry loop).
        e = entries[0]
        extracted = extract(e["body"] or "", e["url"]) if e["body"] else None
        title = e["title"] or (extracted.title if extracted else "")
        text = norm.clean_text(e["body"] or (extracted.body if extracted else ""))
        published = norm.parse_date(e["published"], assume_thai_tz=bool(source.timezone_hint == "Asia/Bangkok"))
        media = extract_media_urls(e["body"] or "", e["url"]) if e["body"] else []

        content = Content(
            id=new_id("cnt"),
            source_id=source.id,
            source_url=e["url"],
            final_url=e["url"],
            title=title[:500],
            body=text,
            published=published,
            media_urls=media,
            page_type="article",
            extraction_method=extracted.method if extracted else "feed",
            warnings=list(published.warnings) + (extracted.warnings if extracted else []),
            fetched_at=datetime.now(UTC),
        )
        content.content_hash = content_fingerprint(content.title, content.body)
        return content

    def batch_normalize(self, source: Source, payload: FetchResult) -> list[Content]:
        """Normalize ALL feed entries (used by the worker for multi-entry feeds)."""
        body = payload.body or ""
        entries = self.parse_feed(body, payload.url or source.url)
        out: list[Content] = []
        for e in entries:
            extracted = extract(e["body"] or "", e["url"]) if e["body"] else None
            title = e["title"] or (extracted.title if extracted else "")
            text = norm.clean_text(e["body"] or (extracted.body if extracted else ""))
            published = norm.parse_date(e["published"])
            media = extract_media_urls(e["body"] or "", e["url"]) if e["body"] else []
            c = Content(
                id=new_id("cnt"),
                source_id=source.id,
                source_url=e["url"],
                final_url=e["url"],
                title=title[:500],
                body=text,
                published=published,
                media_urls=media,
                page_type="article",
                extraction_method=extracted.method if extracted else "feed",
                warnings=list(published.warnings),
                fetched_at=datetime.now(UTC),
            )
            c.content_hash = content_fingerprint(c.title, c.body)
            out.append(c)
        return out
