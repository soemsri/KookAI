"""Multi-layer extraction (spec 6.1), ordered by accuracy:

1. JSON-LD (NewsArticle / Article / Product / BlogPosting)
2. OpenGraph / meta tags
3. Semantic main-container DOM (strip script/style/nav/footer/header/aside/form
   and ad-/sponsor/sidebar/comment/share containers)
4. HTML table parser (data pages)

Each layer reports which method produced the result so provenance is traceable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup

ARTICLE_LD_TYPES = {"NewsArticle", "Article", "BlogPosting", "Blog", "Product", "WebPage", "Report", "JobPosting"}

# Containers removed before text extraction.
STRIP_TAGS = ("script", "style", "noscript", "iframe", "form", "nav", "footer", "header", "aside")
STRIP_CLASS_FRAGMENTS = (
    "ad-", "-ad", "advert", "sponsor", "sidebar", "comment", "share", "social",
    "related", "newsletter", "popup", "modal", "cookie", "breadcrumb", "menu",
)


@dataclass
class ExtractionResult:
    title: str = ""
    body: str = ""
    date_candidates: list[str] = field(default_factory=list)
    price_candidates: list[str] = field(default_factory=list)
    category: str | None = None
    method: str = "none"  # jsonld|opengraph|dom|table|feed|none
    page_type_hint: str = "unknown"
    warnings: list[str] = field(default_factory=list)


def _parse_jsonld(soup: BeautifulSoup) -> dict | None:
    for script in soup.find_all("script", type=re.compile(r"ld\+json", re.IGNORECASE)):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict) and _ld_type_matches(item):
                return item
    return None


def _ld_type_matches(item: dict) -> bool:
    t = item.get("@type")
    if isinstance(t, list):
        return any(str(x) in ARTICLE_LD_TYPES for x in t)
    return str(t) in ARTICLE_LD_TYPES


def _flatten_ld(value) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("value") or "")
    if isinstance(value, list):
        return " ".join(filter(None, (_flatten_ld(v) for v in value)))
    return str(value) if value is not None else ""


def extract_from_jsonld(soup: BeautifulSoup) -> ExtractionResult | None:
    item = _parse_jsonld(soup)
    if item is None:
        return None
    result = ExtractionResult(method="jsonld")
    result.title = _flatten_ld(item.get("headline") or item.get("name"))[:500]
    article_body = item.get("articleBody")
    if isinstance(article_body, str) and article_body.strip():
        result.body = article_body
    desc = item.get("description")
    if isinstance(desc, str):
        result.date_candidates.append(_flatten_ld(item.get("datePublished") or ""))
        for key in ("datePublished", "dateCreated", "dateModified"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                result.date_candidates.append(val.strip())
    author = item.get("author")
    if isinstance(author, dict):
        result.category = None  # authors are PII-adjacent; not stored as category
    offer = item.get("offers")
    if isinstance(offer, dict):
        price = offer.get("price")
        if price is not None:
            result.price_candidates.append(str(price))
        cur = offer.get("priceCurrency")
        if isinstance(cur, str):
            result.category = result.category  # currency handled by normalize
    if item.get("articleSection"):
        result.category = _flatten_ld(item.get("articleSection"))[:100] or None
    ld_type = item.get("@type")
    result.page_type_hint = "article" if str(ld_type) in ("NewsArticle", "Article", "BlogPosting") else (
        "data" if str(ld_type) == "Product" else "article"
    )
    if not result.body:
        result.warnings.append("jsonld_missing_articleBody")
        return None  # fall through to next layer
    return result


def extract_from_opengraph(soup: BeautifulSoup) -> ExtractionResult:
    result = ExtractionResult(method="opengraph")

    def meta(*names: str) -> str:
        for name in names:
            tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
            if tag and tag.get("content"):
                return str(tag["content"])
        return ""

    result.title = meta("og:title", "twitter:title")[:500]
    description = meta("og:description", "description", "twitter:description")
    result.body = description
    for key in ("og:published_time", "article:published_time", "date", "pubdate", "og:modified_time"):
        val = meta(key)
        if val:
            result.date_candidates.append(val)
    og_type = meta("og:type")
    if og_type and "article" in og_type.lower():
        result.page_type_hint = "article"
    if meta("product:price:amount", "og:price:amount"):
        result.price_candidates.append(meta("product:price:amount", "og:price:amount"))
    if not result.body:
        result.warnings.append("opengraph_empty")
    return result


def _should_strip(tag) -> bool:
    if tag.name in STRIP_TAGS:
        return True
    for attr in ("class", "id", "role"):
        value = tag.get(attr)
        if isinstance(value, list):
            value = " ".join(value)
        if value and any(frag in str(value).lower() for frag in STRIP_CLASS_FRAGMENTS):
            return True
    return False


def extract_from_dom(soup: BeautifulSoup) -> ExtractionResult:
    """Semantic main-container extraction with aggressive noise stripping."""
    result = ExtractionResult(method="dom")

    title_tag = soup.find("title")
    if title_tag:
        result.title = title_tag.get_text(" ", strip=True)[:500]
    h1 = soup.find("h1")
    if h1 and not result.title:
        result.title = h1.get_text(" ", strip=True)[:500]

    # Time elements / meta in head.
    for time_tag in soup.find_all("time"):
        val = time_tag.get("datetime") or time_tag.get_text(strip=True)
        if val:
            result.date_candidates.append(str(val))

    # Choose the main container: <article> > [role=main] > <main> > body.
    container = (
        soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.find("main")
        or soup.body
        or soup
    )

    # Deep-copy then strip noise.
    import copy

    work = copy.copy(container) if container.name is None else BeautifulSoup(str(container), "lxml")
    for tag in work.find_all(True):
        if _should_strip(tag):
            tag.decompose()

    paragraphs = [p.get_text(" ", strip=True) for p in work.find_all(["p", "li", "td", "blockquote"])]
    text = "\n".join(p for p in paragraphs if p and len(p) > 1)
    if not text.strip():
        text = work.get_text(" ", strip=True)
    result.body = text
    if not result.body:
        result.warnings.append("dom_empty_body")
    return result


def extract_from_tables(soup: BeautifulSoup) -> ExtractionResult:
    """HTML table parser for data pages (listings, price tables)."""
    result = ExtractionResult(method="table", page_type_hint="data")
    tables = soup.find_all("table")
    if not tables:
        result.warnings.append("no_tables")
        return result
    rows_text: list[str] = []
    for table in tables[:5]:
        for tr in table.find_all("tr")[:100]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if any(cells):
                rows_text.append(" | ".join(cells))
    result.body = "\n".join(rows_text)
    if not result.body:
        result.warnings.append("tables_empty")
    return result


def _looks_like_listing(soup: BeautifulSoup, body_text: str) -> bool:
    """Conservative listing heuristic: short prose + most visible text is anchors."""
    if len(body_text) >= 600:  # real articles carry prose; listings do not
        return False
    anchors = soup.find_all("a")
    if len(anchors) < 3:
        return False
    total_chars = len(soup.get_text(" ", strip=True))
    if total_chars == 0:
        return False
    link_chars = sum(len(a.get_text(" ", strip=True)) for a in anchors)
    return link_chars / total_chars >= 0.7


def extract(html: str, final_url: str = "") -> ExtractionResult:
    """Run the layered extraction pipeline; first layer with a usable body wins."""
    soup = BeautifulSoup(html, "lxml")

    # Layer 1: JSON-LD.
    try:
        ld = extract_from_jsonld(soup)
        if ld is not None and ld.body.strip():
            # Fill gaps from OG/DOM without overriding JSON-LD values.
            og = extract_from_opengraph(soup)
            if not ld.title:
                ld.title = og.title
            if not ld.date_candidates:
                ld.date_candidates = og.date_candidates
            return ld
    except Exception:  # noqa: BLE001 - a broken JSON-LD block must not kill extraction
        pass

    # Layer 2: OpenGraph.
    og = extract_from_opengraph(soup)
    if og.body.strip() and len(og.body) > 120:
        # OG description alone is thin for articles; augment with DOM text.
        dom = extract_from_dom(soup)
        if dom.body and len(dom.body) > len(og.body):
            og.body = dom.body
            og.method = "opengraph+dom"
        return og

    # Layer 3: semantic DOM.
    dom = extract_from_dom(soup)
    if dom.body.strip():
        if _looks_like_listing(soup, dom.body):
            dom.page_type_hint = "listing"
            dom.warnings.append("listing_heuristic")
        return dom

    # Layer 4: tables.
    table = extract_from_tables(soup)
    if table.body.strip():
        return table

    return ExtractionResult(method="none", warnings=["all_layers_empty"])
