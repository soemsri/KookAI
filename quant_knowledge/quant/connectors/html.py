"""Static-web / listing connector (Tier 2: httpx + JSON-LD/DOM extraction).

Discovery walks listing links (conservative: same-host, tracking params
stripped only). Fetch returns the page payload; normalize runs the layered
extraction pipeline. SPA targets are escalated to the browser worker
(source_type=web_spa) - never silently downgraded.
"""

from __future__ import annotations

from datetime import UTC, datetime
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from ..core.contracts import Content, Source
from ..core.ids import canonical_url, content_fingerprint, new_id
from ..pipeline import normalize as norm
from ..pipeline.extract import extract
from ..pipeline.media import extract_media_urls
from .base import Connector, DiscoverResult, FetchResult, ProbeResult, register_connector

LISTING_LINK_LIMIT = 200


def _same_host(a: str, b: str) -> bool:
    return (urlsplit(a).hostname or "") == (urlsplit(b).hostname or "")


@register_connector
class HtmlConnector(Connector):
    source_type = "web_static"

    def probe(self, source: Source) -> ProbeResult:
        return ProbeResult(ok=True, structure={"kind": source.url_kind.value})

    def discover(self, source: Source, cursor: str | None) -> DiscoverResult:
        raise NotImplementedError("HtmlConnector.discover requires a fetched listing payload")

    @staticmethod
    def discover_from_listing(html: str, base_url: str, limit: int = LISTING_LINK_LIMIT) -> list[str]:
        """Extract same-host item links from a listing page (tracking params stripped)."""
        soup = BeautifulSoup(html, "lxml")
        seen: set[str] = set()
        out: list[str] = []
        for a in soup.find_all("a", href=True):
            href = urljoin(base_url, str(a["href"]))
            if not href.startswith(("http://", "https://")):
                continue
            if not _same_host(href, base_url):
                continue
            canon = canonical_url(href)
            if canon in seen or canon == canonical_url(base_url):
                continue
            seen.add(canon)
            out.append(canon)
            if len(out) >= limit:
                break
        return out

    def fetch(self, source: Source, item_ref: str | None) -> FetchResult:
        raise NotImplementedError("fetch is performed by the worker via SafeHttpClient")

    def normalize(self, source: Source, payload: FetchResult) -> Content:
        html = payload.body or ""
        url = payload.url or source.url
        extracted = extract(html, url)
        media = extract_media_urls(html, url)
        date_raw = extracted.date_candidates[0] if extracted.date_candidates else None
        published = norm.parse_date(date_raw)
        price, currency = norm.parse_price(
            extracted.price_candidates[0] if extracted.price_candidates else None
        )
        area = norm.parse_land_area(extracted.body)

        content = Content(
            id=new_id("cnt"),
            source_id=source.id,
            source_url=url,
            final_url=payload.url or None,
            title=norm.clean_text(extracted.title)[:500],
            body=norm.clean_text(extracted.body),
            published=published,
            price=price,
            currency=currency,
            area_sq_meters=area,
            media_urls=media,
            category=extracted.category,
            page_type=extracted.page_type_hint,
            extraction_method=extracted.method,
            warnings=list(published.warnings) + extracted.warnings,
            fetched_at=datetime.now(UTC),
        )
        content.content_hash = content_fingerprint(content.title, content.body)
        return content
