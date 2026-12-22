"""Safe HTTP client: the single egress path for all Tier-2/3 fetches.

Defense chain per request (spec 7):
1. SSRF validation of the initial URL (scheme, hostname, DNS -> IP policy).
2. robots.txt check (RFC 9309 engine, enforce/audit modes).
3. Per-domain rate limiter acquire (pacing + jitter + hourly budget).
4. Auto-redirect DISABLED: redirects are walked manually, max 5 hops, each hop
   re-validated (fresh DNS + IP policy).
5. Streaming response read under 10 MB cap + gzip/deflate 50:1 ratio guard.
6. Error classification: 429/5xx -> retryable w/ Retry-After + backoff + domain
   cooldown; 401/403/CAPTCHA -> blocked (never bypassed); 404/410 distinct.
7. ETag / If-Modified-Since support -> not_modified outcome.

Exception messages and stored errors contain classifications only - NEVER raw
upstream bodies (security hygiene).
"""

from __future__ import annotations

import logging
from urllib.parse import urljoin, urlsplit

import httpx

from ..config import Settings, get_settings
from ..core.contracts import FetchOutcome
from ..core.errors import classify_exception, classify_http
from ..core.exceptions import SSRFViolation
from ..core.ratelimit import DomainRateLimiter
from ..core.security.response_guard import GuardedStream
from ..core.security.robots import RobotsEngine
from ..core.security.ssrf import validate_url
from ..egress.proxy_pool import ProxyPool, install_socks5_timeout_guard, to_socks5h
from ..egress.tor import assert_tor_allowed, normalize_tor_socks
from .base import FetchResult

log = logging.getLogger("quant.http")

REDIRECT_STATUSES = {301, 302, 303, 307, 308}
SAFE_HEADER_ALLOWLIST = {"etag", "last-modified", "content-type", "retry-after", "cache-control", "vary"}


class SafeHttpClient:
    def __init__(
        self,
        settings: Settings | None = None,
        rate_limiter: DomainRateLimiter | None = None,
        robots: RobotsEngine | None = None,
        proxy_pool: ProxyPool | None = None,
    ):
        self.settings = settings or get_settings()
        self.rate_limiter = rate_limiter or DomainRateLimiter(self.settings.profile())
        self.robots = robots or RobotsEngine(mode=self.settings.robots_mode)
        self.proxy_pool = proxy_pool
        self._clients: dict[str, httpx.Client] = {}
        if self.settings.egress_mode in ("proxy", "tor") and not install_socks5_timeout_guard():
            log.warning("httpcore missing - SOCKS5 timeout guard NOT installed")

    # --- robots ---------------------------------------------------------------

    def _ensure_robots(self, url: str) -> None:
        host = (urlsplit(url).hostname or "").lower()
        if self.robots.has(host):  # already fetched/cached
            return
        robots_url = urljoin(url, "/robots.txt")
        try:
            validate_url(robots_url, allow_loopback=self.settings.sandbox_allow_loopback)
        except SSRFViolation as exc:
            log.warning("robots.txt url rejected for %s: %s", host, exc)
            self.robots.ingest(host, 500, None)  # unreachable -> conservative disallow
            return
        try:
            client = self._client_for(url)
            resp = client.get(robots_url, timeout=10.0)
            text = resp.text[:64 * 1024] if resp.status_code < 500 else None
            self.robots.ingest(host, resp.status_code, text)
        except httpx.HTTPError as exc:
            log.info("robots.txt fetch failed for %s: %s", host, type(exc).__name__)
            self.robots.ingest(host, 500, None)

    # --- client factory ---------------------------------------------------------

    def _client_for(self, url: str) -> httpx.Client:
        key = "direct"
        proxy_url: str | None = None
        if self.settings.egress_mode == "tor":
            assert_tor_allowed(url)
            proxy_url = normalize_tor_socks(self.settings.tor_socks)
            key = "tor"
        elif self.settings.egress_mode == "proxy" and self.proxy_pool is not None:
            cand = self.proxy_pool.pick(domain=urlsplit(url).hostname)
            if cand is None:
                raise RuntimeError("no healthy proxy available")
            proxy_url = to_socks5h(cand.url)
            key = f"proxy:{cand.safe_url}"
        if key in self._clients:
            return self._clients[key]
        kwargs: dict = {
            "follow_redirects": False,  # NEVER automatic: we walk hops ourselves
            "timeout": httpx.Timeout(self.settings.request_timeout_seconds),
            "headers": {"User-Agent": "QuantKnowledgeBot/0.1 (+ respectful crawler)"},
        }
        if proxy_url:
            kwargs["proxy"] = proxy_url  # httpx>=0.26; socks5h needs httpx-socks
        client = httpx.Client(**kwargs)
        self._clients[key] = client
        return client

    # --- main entry ---------------------------------------------------------------

    def get(
        self,
        url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        max_bytes: int | None = None,
    ) -> FetchResult:
        max_bytes = max_bytes or self.settings.max_response_bytes

        # 1. SSRF: initial URL.
        try:
            validate_url(url, allow_loopback=self.settings.sandbox_allow_loopback)
        except SSRFViolation as exc:
            return FetchResult(outcome=FetchOutcome.BLOCKED, reason=f"ssrf:{exc}", url=url)

        # 2. robots.txt (fetch + cache per host, then decide).
        self._ensure_robots(url)
        decision = self.robots.check(url)
        if not decision.allowed:
            return FetchResult(outcome=FetchOutcome.BLOCKED, reason="robots_disallowed", url=url)

        # 3. Rate limiter.
        if not self.rate_limiter.acquire(url, timeout=self.settings.request_timeout_seconds * 3):
            return FetchResult(
                outcome=FetchOutcome.RETRYABLE,
                reason="rate_limit_budget_exhausted",
                url=url,
            )

        request_headers: dict[str, str] = {}
        if etag:
            request_headers["If-None-Match"] = etag
        if last_modified:
            request_headers["If-Modified-Since"] = last_modified

        current = url
        hops = 0
        while True:
            client = self._client_for(current)
            try:
                # stream=True keeps the raw (compressed) body unread until we
                # pull it through GuardedStream - required for iter_raw().
                resp = client.send(
                    client.build_request("GET", current, headers=request_headers),
                    stream=True,
                )
            except httpx.TimeoutException as exc:
                cls = classify_exception(exc)
                self.rate_limiter.release(current, pacing=False)
                self.rate_limiter.cooldown(current, cls.domain_cooldown)
                return FetchResult(outcome=cls.outcome, reason=cls.reason, url=current)
            except httpx.HTTPError as exc:
                cls = classify_exception(exc)
                self.rate_limiter.release(current, pacing=False)
                return FetchResult(outcome=cls.outcome, reason=cls.reason, url=current)

            if resp.status_code in REDIRECT_STATUSES:
                resp.close()
                hops += 1
                if hops > self.settings.max_redirect_hops:
                    return FetchResult(outcome=FetchOutcome.BLOCKED,
                                       reason="redirect_chain_too_long", url=current)
                location = resp.headers.get("location")
                if not location:
                    return FetchResult(outcome=FetchOutcome.RETRYABLE, status=resp.status_code,
                                       reason="redirect_without_location", url=current)
                current = urljoin(current, location)
                # SSRF: re-validate every hop with fresh DNS.
                try:
                    validate_url(current, allow_loopback=self.settings.sandbox_allow_loopback)
                except SSRFViolation as exc:
                    return FetchResult(outcome=FetchOutcome.BLOCKED,
                                       reason=f"ssrf_redirect_hop:{exc}", url=current)
                continue

            # 304 -> not_modified (ETag / If-Modified-Since honored).
            if resp.status_code == 304:
                resp.close()
                self.rate_limiter.release(current)
                return FetchResult(
                    outcome=FetchOutcome.NOT_MODIFIED, status=304, url=current,
                    headers=_safe_headers(resp.headers),
                )

            # 4/5. Streamed, capped read.
            encoding = resp.headers.get("content-encoding", "").lower() or None
            stream = GuardedStream(
                iter(_iter_raw(resp)),
                max_bytes=max_bytes,
                max_ratio=self.settings.max_decompress_ratio,
                encoding=encoding,
            )
            try:
                body = stream.read_all()
            except Exception as exc:  # ResponseCapExceeded / DecompressionBomb
                resp.close()
                self.rate_limiter.release(current, pacing=False)
                return FetchResult(outcome=FetchOutcome.BLOCKED, status=resp.status_code,
                                   reason=f"response_guard:{type(exc).__name__}", url=current)
            resp.close()

            headers = _safe_headers(resp.headers)
            # 6. Classification.
            snippet = body[:4096].decode("utf-8", errors="replace") if resp.status_code >= 400 else ""
            cls = classify_http(
                resp.status_code,
                body_snippet=snippet,
                retry_after_header=resp.headers.get("retry-after"),
            )
            self.rate_limiter.release(current)
            if cls.retryable:
                self.rate_limiter.cooldown(current, cls.domain_cooldown)
                if cls.rotate_proxy and self.proxy_pool is not None:
                    cand = self.proxy_pool.pick(domain=urlsplit(current).hostname)
                    if cand is not None:
                        self.proxy_pool.report_failure(cand)  # force rotation away
            return FetchResult(
                outcome=cls.outcome,
                status=resp.status_code,
                url=current,
                body=body.decode("utf-8", errors="replace") if cls.outcome == FetchOutcome.OK else None,
                headers=headers,
                reason=cls.reason,
                retry_after=cls.backoff or cls.retry_after,
            )

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()


def _iter_raw(resp: httpx.Response):
    """Yield raw (still-compressed) chunks from an httpx response."""
    for chunk in resp.iter_raw(chunk_size=65536):
        if chunk:
            yield chunk


def _safe_headers(headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() in SAFE_HEADER_ALLOWLIST}
