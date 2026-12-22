"""Deterministic quality gate (spec 6.5) - no AI, zero token cost.

Rejects empty/placeholder/listing/data-only pages BEFORE they reach Gold.
HTTP 200 is NEVER treated as success by itself. Rejected content is quarantined
with a rule_version stamp; accepted Gold records are never overwritten by
failed/empty refetch results (that protection lives in storage.gold.upsert_content).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.contracts import Content

RULE_VERSION = "qg-1.0.0"

# Placeholders seen on bot-wall / JS-only pages that return HTTP 200.
PLACEHOLDER_PATTERNS = (
    "no text content available",
    "untitled",
    "javascript is required",
    "please enable javascript",
    "please enable cookies",
    "enable js to continue",
    "403 forbidden",
    "access denied",
    "are you a robot",
    "checking your browser",
    "just a moment",
    "verify you are human",
    "captcha",
    "sign in to continue",
    "subscribe to continue reading",
    "this content is unavailable",
    "page not found",
    "error occurred",
)

# Pure listing/navigation pages carry almost no prose.
MIN_BODY_CHARS = 200
LINK_DENSITY_WARN = 0.7  # anchor text vs body text ratio


@dataclass
class GateVerdict:
    accepted: bool
    status: str  # accepted | rejected_empty | rejected_placeholder | rejected_listing | rejected_schema
    reason: str = ""
    rule_version: str = RULE_VERSION
    details: dict = field(default_factory=dict)


def _body_text(content: Content) -> str:
    return (content.body or "").strip()


def _link_density(html: str) -> float:
    """Rough anchor-text density; used as a listing-page signal."""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        body_text = soup.get_text(" ", strip=True)
        links_text = " ".join(a.get_text(" ", strip=True) for a in soup.find_all("a"))
        if not body_text:
            return 1.0
        return len(links_text) / max(1, len(body_text))
    except Exception:  # noqa: BLE001
        return 0.0


def evaluate(content: Content, raw_html: str | None = None) -> GateVerdict:
    """Run all deterministic rules. Returns the first failure, or accepted."""
    body = _body_text(content)

    # Rule 1: schema validity (Pydantic contract already enforced upstream).
    if not content.schema_valid:
        return GateVerdict(False, "rejected_schema", "contract_validation_failed")

    # Rule 2: empty body. A title alone is never content (spec 6.5) - titled
    # but empty pages (sitemap stubs, bot walls) are rejected too.
    if not body:
        return GateVerdict(
            False, "rejected_empty",
            "no_title_no_body" if not (content.title or "").strip() else "empty_body_with_title",
        )

    # Rule 3: placeholder content (HTTP 200 != success).
    lowered = body.lower()
    for pattern in PLACEHOLDER_PATTERNS:
        if lowered.startswith(pattern) or (pattern in lowered and len(body) < 400):
            return GateVerdict(False, "rejected_placeholder", f"placeholder:{pattern}")

    # Rule 4: too-short body for an article-shaped page.
    if content.page_type == "article" and len(body) < MIN_BODY_CHARS:
        return GateVerdict(
            False, "rejected_empty", f"body_too_short:{len(body)}<{MIN_BODY_CHARS}",
            details={"body_len": len(body)},
        )

    # Rule 5: listing/data pages without enough prose get flagged but kept
    # (they may be legitimate data pages); only reject when page_type says
    # article yet the content looks like a listing.
    if raw_html is not None and content.page_type == "article":
        density = _link_density(raw_html)
        if density >= LINK_DENSITY_WARN and len(body) < 600:
            return GateVerdict(
                False, "rejected_listing", f"link_density:{density:.2f}",
                details={"link_density": round(density, 3)},
            )

    # Rule 6: identity sanity - source_url must be http(s) and non-empty.
    url = content.source_url or ""
    if not re.match(r"^https?://", url):
        return GateVerdict(False, "rejected_schema", "invalid_source_url")

    # Rule 7: date warnings are advisory, not fatal - but a fabricated
    # datetime without evidence is a contract violation caught upstream.
    return GateVerdict(True, "accepted", details={"body_len": len(body)})


def verdict_to_status(verdict: GateVerdict) -> str:
    """Map a verdict onto the Content.quality_status field."""
    return "accepted" if verdict.accepted else "rejected"
