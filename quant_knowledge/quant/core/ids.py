"""Conservative URL identity, dedup fingerprints, and idempotency keys."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Tracking params we strip. Everything else is MEANINGFUL and must be preserved
# (e.g. signed media URLs, pagination, affiliate-free but content-bearing params).
TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "dclid", "msclkid"}

# Host alias normalization: canonicalize known aliases so the same page from
# different hostnames dedups to one identity.
HOST_ALIASES = {
    "twitter.com": "x.com",
    "www.twitter.com": "x.com",
    "m.twitter.com": "x.com",
    "mobile.twitter.com": "x.com",
    "m.wikipedia.org": "wikipedia.org",
    "www.wikipedia.org": "wikipedia.org",
    "m.youtube.com": "youtube.com",
    "www.youtube.com": "youtube.com",
}

DEFAULT_PORTS = {"http": 80, "https": 443}


def normalize_host(host: str) -> str:
    host = (host or "").lower().strip()
    if host.startswith("www."):
        host = host[4:]
    return HOST_ALIASES.get(host, host)


def canonical_url(url: str, keep_query: bool = True) -> str:
    """Normalize a URL for identity/dedup.

    - lowercase host, apply alias map, strip default port, drop fragment
    - strip tracking params ONLY; preserve all other query params (signed URLs!)
    """
    if not url:
        return ""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        return url.strip()
    host = normalize_host(parts.hostname or "")
    port = parts.port
    if port and DEFAULT_PORTS.get(parts.scheme) == port:
        port = None
    netloc = host + (f":{port}" if port else "")
    path = parts.path or "/"
    query = ""
    if keep_query and parts.query:
        kept = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in TRACKING_PARAMS]
        query = urlencode(kept)
    return urlunsplit((parts.scheme, netloc, path, query, ""))


def content_fingerprint(title: str, body: str) -> str:
    """SHA-256 content fingerprint over normalized title+body."""
    h = hashlib.sha256()
    h.update((title or "").strip().encode("utf-8"))
    h.update(b"\x00")
    h.update((body or "").strip().encode("utf-8"))
    return h.hexdigest()


def job_idempotency_key(canonical: str, queue_name: str, when: datetime | date | None = None) -> str:
    """sha256(canonical_url + queue_name + date_bucket): same URL enqueued twice in the
    same day-bucket for the same queue collapses to one job. Accepts datetime or date."""
    if when is None:
        when = datetime.now(UTC)
    if isinstance(when, datetime):
        bucket = when.astimezone(UTC).strftime("%Y-%m-%d")
    else:
        bucket = when.isoformat()
    return hashlib.sha256(f"{canonical}|{queue_name}|{bucket}".encode()).hexdigest()


def content_idempotency_key(source_url: str, fingerprint: str) -> str:
    """sha256(source_url + content_hash): stable across retries and re-ingests."""
    return hashlib.sha256(f"{canonical_url(source_url)}|{fingerprint}".encode()).hexdigest()


def new_id(prefix: str) -> str:
    import uuid

    return f"{prefix}_{uuid.uuid4().hex}"
