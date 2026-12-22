"""Conservative media URL extraction (spec 6.3).

RULES:
- URLs only. Image files are NEVER downloaded (project compliance).
- Extract from article scope: <img>, <picture><source>, srcset, lazy attributes
  (data-src, data-original, data-lazy-src), gallery JSON hints.
- Cut logo/avatar/tracker/sidebar images via attribute+class heuristics.
- Resolve relative URLs against final URL + <base href>.
- Allow only http/https; drop data:/blob: schemes.
- NEVER strip query params from media URLs (signed URLs must keep working).
- Record role (cover|inline|gallery|thumbnail), caption, credit, url_access_mode.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from ..core.contracts import MediaRef

# Attributes that commonly carry lazy-loaded image URLs.
LAZY_ATTRS = ("data-src", "data-original", "data-lazy-src", "data-echo", "data-actualsrc", "lazy-src")

# Class/id/name fragments that mark non-content images.
SKIP_FRAGMENTS = (
    "logo", "avatar", "icon", "sprite", "tracker", "pixel", "badge", "button",
    "sidebar", "advert", "ad-", "-ad", "sponsor", "banner-ad", "gravatar",
    "emoji", "smiley", "widget",
)

SIGNED_PARAM_RE = re.compile(
    r"(x-amz-|x-goog-|signature=|expires=|x-expires=|token=|sig=|policy=|key-id=)", re.IGNORECASE
)


def _is_skip_token(token: str) -> bool:
    t = token.lower()
    return any(frag in t for frag in SKIP_FRAGMENTS)


def _img_is_decorative(img) -> bool:
    """Heuristic cut for logo/avatar/tracker/sidebar images."""
    for attr in ("class", "id", "alt", "name", "role"):
        value = img.get(attr)
        if isinstance(value, list):
            value = " ".join(value)
        if value and _is_skip_token(str(value)):
            # 1x1 tracking pixels are decorative regardless of naming.
            return True
    width, height = img.get("width"), img.get("height")
    try:
        if width and int(width) <= 2 and height and int(height) <= 2:
            return True
    except (TypeError, ValueError):
        pass
    # Inside nav/aside/footer/sidebar containers?
    for parent in img.parents:
        if parent.name in ("nav", "aside", "footer", "header"):
            return True
        classes = " ".join(parent.get("class") or []) if parent.name else ""
        if classes and any(_is_skip_token(classes)):
            return True
    return False


def _access_mode(url: str) -> str:
    query = urlsplit(url).query.lower()
    if SIGNED_PARAM_RE.search(query):
        return "signed"
    return "unknown"


def _candidate_urls(img) -> list[str]:
    urls: list[str] = []
    src = img.get("src")
    if src:
        urls.append(str(src))
    for attr in LAZY_ATTRS:
        val = img.get(attr)
        if val:
            urls.append(str(val))
    srcset = img.get("srcset") or img.get("data-srcset")
    if srcset:
        # Take the largest candidate; keep its full query string.
        candidates = []
        for part in str(srcset).split(","):
            tokens = part.strip().split()
            if tokens:
                candidates.append(tokens[0])
        if candidates:
            urls.append(candidates[-1])
    return urls


def extract_media_urls(html: str, final_url: str, *, scope_selector: str = "article") -> list[MediaRef]:
    """Extract article-scope media URLs from HTML. URLs only - no downloads."""
    soup = BeautifulSoup(html, "lxml")

    # <base href> resolution context.
    base_tag = soup.find("base", href=True)
    base = urljoin(final_url, base_tag["href"]) if base_tag else final_url

    scope = soup.select_one(scope_selector) or soup.find("main") or soup.body or soup

    refs: list[MediaRef] = []
    seen: set[str] = set()
    position = 0

    def add(raw: str, role: str, caption: str | None = None, credit: str | None = None) -> None:
        nonlocal position
        if not raw:
            return
        raw = raw.strip()
        if raw.startswith(("data:", "blob:", "javascript:")):
            return  # dangerous/opaque schemes dropped
        absolute = urljoin(base, raw)
        parts = urlsplit(absolute)
        if parts.scheme not in ("http", "https"):
            return
        if absolute in seen:
            return
        seen.add(absolute)
        position += 1
        if role == "auto":
            role = "cover" if position == 1 else "inline"
        refs.append(
            MediaRef(
                url=absolute,  # query params preserved verbatim (signed URLs!)
                role=role,
                caption=caption,
                credit=credit,
                url_access_mode=_access_mode(absolute),
            )
        )

    for img in scope.find_all("img"):
        if _img_is_decorative(img):
            continue
        candidates = _candidate_urls(img)
        if not candidates:
            continue
        caption = None
        figcaption = img.find_parent("figure")
        if figcaption and figcaption.find("figcaption"):
            caption = figcaption.find("figcaption").get_text(" ", strip=True)[:300]
        if not caption and img.get("alt"):
            caption = str(img.get("alt"))[:300]
        credit = img.get("data-credit") or img.get("credit")
        role = "auto"
        add(candidates[0], role, caption, str(credit) if credit else None)

    # <picture><source srcset>
    for source in scope.find_all("source"):
        srcset = source.get("srcset") or source.get("data-srcset")
        if not srcset:
            continue
        tokens = str(srcset).split(",")[0].strip().split()
        if tokens:
            add(tokens[0], "gallery")

    # Gallery JSON hints (common in SPA markup): look for ld+json ImageGallery.
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("@type") in ("ImageGallery", "ImageObject"):
                content_url = item.get("contentUrl") or item.get("url")
                if isinstance(content_url, str):
                    add(content_url, "gallery")
    return refs
