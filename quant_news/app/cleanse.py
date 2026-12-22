"""Data Cleansing + Deterministic Quality Gate (no AI).

- Thai date พ.ศ. → ค.ศ. → ISO-8601 UTC
- SHA-256 content dedup
- PDPA masking (phone / email / Thai national ID) in body text
- Placeholder/empty-page rejection: HTTP 200 alone is NEVER success
- Media URLs kept verbatim (query params of signed URLs preserved)
- Refetch failure must never overwrite good gold data (engine only UPSERTs
  on success; this module never deletes)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup

BANGKOK_TZ = timezone(timedelta(hours=7))

THAI_MONTHS = {
    "มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4, "พฤษภาคม": 5, "มิถุนายน": 6,
    "กรกฎาคม": 7, "สิงหาคม": 8, "กันยายน": 9, "ตุลาคม": 10, "พฤศจิกายน": 11, "ธันวาคม": 12,
    "ม.ค.": 1, "ก.พ.": 2, "มี.ค.": 3, "เม.ย.": 4, "พ.ค.": 5, "มิ.ย.": 6,
    "ก.ค.": 7, "ส.ค.": 8, "ก.ย.": 9, "ต.ค.": 10, "พ.ย.": 11, "ธ.ค.": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# ---------------------------------------------------------------- dates

_THAI_DATE_RE = re.compile(
    r"(\d{1,2})\s*([ก-๛A-Za-z\.]{1,12}?)\s*(\d{4})", re.UNICODE)
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?")


def parse_thai_date(text: str) -> Optional[str]:
    """Convert a Thai (พ.ศ.) or ISO date string to ISO-8601 UTC.

    พ.ศ. years are >= 2400; ค.ศ. = พ.ศ. - 543. Naive dates are assumed to be
    Asia/Bangkok (+07:00) and converted to UTC. Returns None if unparseable.
    """
    if not text:
        return None
    text = text.strip()

    m = _THAI_DATE_RE.search(text)
    if m:
        day_s, month_s, year_s = m.groups()
        month = THAI_MONTHS.get(month_s.strip().lower()) or THAI_MONTHS.get(month_s.strip())
        year = int(year_s)
        if month and 1900 <= year <= 2600:
            if year >= 2400:  # พ.ศ.
                year -= 543
            try:
                day = int(day_s)
                # explicit GMT/UTC marker in source (e.g. RFC-822 feeds) wins
                # over the default Asia/Bangkok assumption
                tz = timezone.utc if re.search(r"\b(GMT|UTC)\b", text, re.I) else BANGKOK_TZ
                dt = datetime(year, month, day, 0, 0, 0, tzinfo=tz)
                return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                pass

    m = _ISO_RE.search(text)
    if m:
        s = m.group(0).replace(" ", "T")
        try:
            if s.endswith("Z"):
                dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            elif len(s) == 10:
                dt = datetime.fromisoformat(s).replace(tzinfo=BANGKOK_TZ)
            else:
                dt = datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=BANGKOK_TZ)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------- PDPA mask

_PATTERNS = [
    # Thai phone: mobile 0XX-XXX-XXXX (10) / landline 0X-XXX-XXXX (9)
    (re.compile(r"(?<!\d)0\d{8,9}(?!\d)"), lambda m: m.group(0)[:3] + "-***-" + m.group(0)[-3:]),
    # Thai national ID 1-XXXX-XXXXX-XX-X
    (re.compile(r"(?<!\d)(\d)-(\d{4})-(\d{5})-(\d{2})-(\d)"), r"X-****-*****-XX-X"),
    # email
    (re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})"), r"***@\1"),
    # credit-card-ish 13-19 digits
    (re.compile(r"(?<!\d)\d{13,19}(?!\d)"), lambda m: "****" + m.group(0)[-4:]),
]


def mask_pdp(text: str) -> str:
    """Mask personal data (PDPA) in extracted text."""
    if not text:
        return text
    for rx, repl in _PATTERNS:
        text = rx.sub(repl, text)
    return text


# ---------------------------------------------------------------- extraction

@dataclass
class Extracted:
    title: str = ""
    body: str = ""
    published_at: Optional[str] = None
    media_urls: list[str] = field(default_factory=list)
    jsonld: bool = False


def _abs_url(base: str, href: str) -> Optional[str]:
    """Resolve media URL but KEEP query params (signed URLs) — never strip."""
    if not href:
        return None
    href = href.strip()
    if href.startswith("data:") or href.startswith("javascript:"):
        return None
    absolute = urljoin(base, href)
    parts = urlsplit(absolute)
    if parts.scheme not in ("http", "https"):
        return None
    # drop only the fragment; query string is preserved verbatim
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def extract(html: str, base_url: str) -> Extracted:
    """JSON-LD → OpenGraph → DOM fallback extraction (deterministic)."""
    out = Extracted()
    soup = BeautifulSoup(html, "lxml")

    # --- JSON-LD ---
    for script in soup.find_all("script", type=re.compile(r"ld\+json", re.I)):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        nodes = data if isinstance(data, list) else [data]
        for node in nodes:
            if not isinstance(node, dict):
                continue
            t = node.get("@type", "")
            types = t if isinstance(t, list) else [t]
            if any(str(x).lower() in ("newsarticle", "article", "blogposting") for x in types):
                out.jsonld = True
                out.title = out.title or str(node.get("headline") or node.get("name") or "")
                dp = node.get("datePublished") or node.get("dateCreated")
                if dp:
                    out.published_at = out.published_at or parse_thai_date(str(dp))
                desc = node.get("description")
                if desc and not out.body:
                    out.body = str(desc)
                img = node.get("image")
                if isinstance(img, dict):
                    img = img.get("url")
                if isinstance(img, list) and img:
                    img = img[0]
                if img:
                    u = _abs_url(base_url, str(img))
                    if u:
                        out.media_urls.append(u)

    # --- OpenGraph / meta ---
    def meta(attr: str, key: str) -> Optional[str]:
        tag = soup.find("meta", attrs={attr: key}) or soup.find("meta", attrs={"name": key})
        return tag.get("content") if tag and tag.get("content") else None

    out.title = out.title or (meta("property", "og:title") or "")
    if not out.published_at:
        out.published_at = parse_thai_date(meta("property", "article:published_time")
                                           or meta("property", "og:updated_time") or "")
    og_image = meta("property", "og:image")
    if og_image:
        u = _abs_url(base_url, og_image)
        if u:
            out.media_urls.append(u)

    # --- DOM ---
    for s in soup(["script", "style", "noscript", "iframe", "svg"]):
        s.decompose()
    if not out.title:
        h1 = soup.find("h1")
        out.title = (h1.get_text(" ", strip=True) if h1 else "") or (soup.title.get_text(strip=True) if soup.title else "")
    article = soup.find("article") or soup.find("main") or soup.body
    if article:
        text = re.sub(r"\n{3,}", "\n\n", article.get_text("\n", strip=True))
        if len(text) > len(out.body):
            out.body = text

    # media from DOM (keep signed-URL query params)
    for img in soup.find_all("img", src=True)[:20]:
        u = _abs_url(base_url, img["src"])
        if u and u not in out.media_urls:
            out.media_urls.append(u)

    out.title = re.sub(r"\s+", " ", out.title).strip()
    out.body = re.sub(r"[ \t]{2,}", " ", out.body).strip()
    # dedupe media preserving order
    seen = set()
    out.media_urls = [u for u in out.media_urls if not (u in seen or seen.add(u))]
    return out


# ---------------------------------------------------------------- quality gate

PLACEHOLDER_MARKERS = (
    "กำลังโหลด", "กรุณาเปิด javascript", "please enable javascript",
    "you need to enable javascript", "404 not found", "page not found",
    "not found", "error 404", "loading...", "access denied",
)

MIN_BODY_CHARS = 120  # deterministic floor for a real article page


@dataclass
class QualityResult:
    ok: bool
    reason: str = ""


def quality_gate(title: str, body: str, http_status: int) -> QualityResult:
    """HTTP 200 is never success by itself — content must pass."""
    if http_status != 200:
        return QualityResult(False, f"non-200 status {http_status}")
    if not title or len(title.strip()) < 3:
        return QualityResult(False, "empty/placeholder title")
    text = (body or "").strip()
    if len(text) < MIN_BODY_CHARS:
        return QualityResult(False, f"body too short ({len(text)} < {MIN_BODY_CHARS} chars)")
    low = text.lower()
    for marker in PLACEHOLDER_MARKERS:
        if marker in low and len(text) < 500:
            return QualityResult(False, f"placeholder page (marker: {marker!r})")
    return QualityResult(True)


# ---------------------------------------------------------------- hash / dedup

def content_hash(title: str, body: str) -> str:
    norm = re.sub(r"\s+", " ", f"{title}\n{body}").strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def cleanse_extracted(ex: Extracted, base_url: str) -> dict:
    """Full deterministic pipeline: mask → date → hash."""
    body = mask_pdp(ex.body)
    title = mask_pdp(ex.title)
    published = ex.published_at or parse_thai_date(title)  # last-ditch: date in title
    return {
        "title": title,
        "body": body,
        "published_at": published,
        "media_urls": ex.media_urls,  # query params preserved (signed URLs)
        "content_hash": content_hash(title, body),
        "word_count": len(body.split()),
    }