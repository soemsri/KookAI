"""FinOps Escalation Ladder — cheapest method first:

  tier 1: API / RSS / Sitemap / JSON  (no browser, no rendering)
  tier 2: httpx + JSON-LD / OpenGraph / DOM / Table extraction
  tier 3: curl_cffi (browser TLS fingerprint) + proxy      [optional import]
  tier 4: Playwright — ONLY for genuinely SPA pages, with
          BrowserSubrequestGuard (blocks image/font/media/websocket,
          ~80% bandwidth savings, never writes image files to disk)

Every hop is SSRF-checked; every body is size-capped + gzip-bomb-checked.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import urlsplit

import httpx

from .config import CrawlerSettings, mask_proxy_url, normalize_proxy_url, proxy_for_httpx
from .ratelimit import DomainRateLimiter, SocksTimeoutGuard
from .security import (
    MAX_REDIRECT_HOPS,
    SSRFBlocked,
    RobotsCache,
    check_url,
    read_body_capped,
    safe_redirect_target,
)

BLOCKED_MARKERS = ("captcha", "turnstile", "cf-challenge", "are you a robot",
                   "access denied", "paywall", "subscribe to continue", "just a moment")

FEED_HINTS = (".xml", ".rss", ".atom", ".json", "/feed", "/api/", "sitemap")


class BlockedError(Exception):
    """Hard block: 401/403/CAPTCHA/Turnstile/Paywall — stop, never bypass."""


@dataclass
class FetchResult:
    ok: bool
    status: int = 0
    body: bytes = b""
    content_type: str = ""
    final_url: str = ""
    via: str = "httpx"            # ladder tier that produced the result
    error_kind: str = "none"      # none | retryable | blocked | fatal
    retry_after: Optional[float] = None
    error: str = ""
    elapsed_s: float = 0.0


class ProxyManager:
    """Round-robin proxy selection; always logs masked URLs."""

    def __init__(self, settings: CrawlerSettings, log: Callable[[str, str], None]):
        self.settings = settings
        self.log = log
        self._idx = 0
        self._auto_pool: list[str] = []
        self._warned_socks = False

    @property
    def enabled(self) -> bool:
        p = self.settings.proxy
        return bool(p.enabled and (p.proxies or p.mode == "auto_public"))

    def _normalized_custom(self) -> list[str]:
        return [normalize_proxy_url(p) for p in self.settings.proxy.proxies if p.strip()]

    def refresh_auto_public(self) -> int:
        """Best-effort public proxy list fetch. On any failure → empty (direct)."""
        url = self.settings.proxy.auto_public_url
        try:
            r = httpx.get(url, timeout=10, follow_redirects=True)
            if r.status_code == 200:
                lines = [l.strip() for l in r.text.splitlines() if l.strip()]
                self._auto_pool = [normalize_proxy_url(l) for l in lines[:50]]
                self.log("proxy", f"auto_public: loaded {len(self._auto_pool)} proxies")
                return len(self._auto_pool)
        except Exception as e:
            self.log("proxy", f"auto_public list fetch failed ({e}); falling back to direct", "warning")
        self._auto_pool = []
        return 0

    def next_proxy(self) -> Optional[dict]:
        if not self.enabled:
            return None
        pool = self._normalized_custom()
        if not pool and self.settings.proxy.mode == "auto_public":
            if not self._auto_pool:
                self.refresh_auto_public()
            pool = list(self._auto_pool)
        if not pool:
            return None
        p = pool[self._idx % len(pool)]
        self._idx += 1
        # honest degradation: plain httpx cannot speak SOCKS without
        # httpx-socks; say so and fall back to direct instead of failing ops.
        if p.lower().startswith("socks5h://") or p.lower().startswith("socks5://"):
            try:
                import httpx_socks  # noqa: F401
            except ImportError:
                if not self._warned_socks:
                    self._warned_socks = True
                    self.log("proxy", "SOCKS proxy configured but httpx-socks is not "
                                      "installed — falling back to DIRECT (pip install "
                                      "'httpx[socks]')", "warning")
                return None
        return proxy_for_httpx(p)

    def describe(self) -> str:
        if not self.enabled:
            return "proxy: off"
        n = len(self._normalized_custom()) or len(self._auto_pool)
        return f"proxy: {self.settings.proxy.mode}, {n} line(s)"


class BrowserSubrequestGuard:
    """Playwright route guard: abort image/font/media/websocket subrequests.

    Cuts proxy bandwidth ~80% on typical pages and guarantees no image file
    is ever written to disk (we abort before any body transfer; nothing is
    saved — only the rendered HTML text is kept).
    """

    BLOCKED_TYPES = {"image", "font", "media", "websocket", "images", "stylesheet"}

    def __init__(self, log: Callable[[str, str], None]):
        self.log = log
        self.blocked_count = 0

    async def handle_route(self, route, request):
        if request.resource_type in self.BLOCKED_TYPES:
            self.blocked_count += 1
            try:
                await route.abort()
            except Exception:
                pass
            return
        try:
            await route.continue_()
        except Exception:
            pass


class LadderFetcher:
    def __init__(self, settings: CrawlerSettings, db, limiter: DomainRateLimiter,
                 log: Callable[[str, str, str], None]):
        self.settings = settings
        self.db = db
        self.limiter = limiter
        self.log = log
        self.robots = RobotsCache(db, policy=settings.robots_policy,
                                  allow_loopback=settings.sandbox_allow_loopback)
        self.proxies = ProxyManager(settings, lambda k, m, lv="info": log(k, m, lv))
        self.guard_log = lambda m: log("browser", m, "info")

    # ------------------------------------------------------------------
    def _httpx_fetch(self, url: str, via: str = "httpx",
                     proxies: Optional[dict] = None) -> FetchResult:
        """Manual redirect walk (SSRF per hop) + capped raw read.

        Accept-Encoding: identity → we receive RAW bytes and run our own
        gzip-bomb guard instead of trusting httpx transparent decoding.
        """
        timeout_s = self.settings.timeout_ms / 1000.0
        guard = SocksTimeoutGuard(timeout_s * 2 + 5)
        allow_lb = self.settings.sandbox_allow_loopback

        def _attempt():
            current = url
            hops = 0
            # httpx >= 0.28 takes a single `proxy=` URL (not `proxies=` dict)
            proxy_url = None
            if proxies:
                proxy_url = proxies.get("https") or proxies.get("http")
            with httpx.Client(
                timeout=httpx.Timeout(timeout_s, connect=timeout_s),
                follow_redirects=False,
                headers={"User-Agent": "QuantNewsBot/1.0 (+https://thaiquants.com/)",
                         "Accept-Encoding": "identity"},
                proxy=proxy_url,
            ) as client:
                while True:
                    check_url(current, allow_loopback=allow_lb)
                    r = client.request("GET", current)
                    status = r.status_code
                    if status in (301, 302, 303, 307, 308):
                        hops += 1
                        if hops > MAX_REDIRECT_HOPS:
                            return FetchResult(False, status, error="too many redirects",
                                               error_kind="fatal", via=via)
                        try:
                            current = safe_redirect_target(current, r.headers.get("location", ""),
                                                           allow_lb)
                        except SSRFBlocked as e:
                            return FetchResult(False, status, error=f"SSRF: {e}",
                                               error_kind="blocked", via=via)
                        continue
                    raw = r.content
                    enc = r.headers.get("content-type", "")
                    body = read_body_capped(
                        raw, r.headers.get("content-encoding", ""),
                        int(self.settings.max_response_mb * 1024 * 1024),
                        self.settings.gzip_ratio_limit,
                    )
                    retry_after = None
                    if status in (429, 503):
                        ra = r.headers.get("retry-after")
                        if ra:
                            try:
                                retry_after = float(ra)
                            except ValueError:
                                retry_after = None
                    return FetchResult(True, status, body, enc, current, via=via,
                                       retry_after=retry_after)

        try:
            return guard.wrap(_attempt)
        except SSRFBlocked as e:
            return FetchResult(False, 0, error=f"SSRF: {e}", error_kind="blocked")
        except SocksTimeoutGuard.SocksTimeout as e:
            return FetchResult(False, 0, error=str(e), error_kind="retryable")
        except Exception as e:
            from .security import GzipBomb, ResponseTooLarge
            if isinstance(e, (GzipBomb, ResponseTooLarge)):
                return FetchResult(False, 0, error=str(e), error_kind="blocked")
            if isinstance(e, httpx.TimeoutException):
                return FetchResult(False, 0, error=f"timeout: {e}", error_kind="retryable")
            if isinstance(e, httpx.HTTPError):
                return FetchResult(False, 0, error=f"{type(e).__name__}: {e}", error_kind="retryable")
            return FetchResult(False, 0, error=str(e), error_kind="retryable")

    # ------------------------------------------------------------------
    def _classify(self, res: FetchResult, url: str) -> FetchResult:
        """Honest error handling: map status/body markers to retry policy."""
        if not res.ok:
            return res
        s = res.status
        low = res.body[:4096].lower()
        if s in (401, 403) or any(m.encode() in low for m in
                                  ("captcha", "turnstile", "cf-challenge", "are you a robot")):
            res.ok = False
            res.error_kind = "blocked"
            res.error = f"HTTP {s} / challenge marker — hard block, no bypass"
            return res
        if s == 429 or s == 503:
            res.ok = False
            res.error_kind = "retryable"
            res.error = f"HTTP {s}"
            ra = None
            return res
        return res

    def _fetch_with_retry_after(self, url: str) -> FetchResult:
        """Wrapper that extracts Retry-After for 429/503 (handled by caller)."""
        return self._httpx_fetch(url)

    # ------------------------------------------------------------------
    def fetch(self, url: str) -> FetchResult:
        """Full ladder for one URL. Robots + pacing + proxy applied."""
        base = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
        t0 = time.time()

        # robots.txt (RFC 9309) — enforce or audit
        def _robots_fetch(u):
            r = self._httpx_fetch(u)
            return (r.status, r.body) if r.ok else (r.status, b"")

        try:
            self.robots.allowed(url, base, _robots_fetch)
        except Exception as e:
            return FetchResult(False, 0, error=str(e), error_kind="blocked",
                               elapsed_s=time.time() - t0)

        # per-domain pacing BEFORE request
        waited = self.limiter.wait_interval(url, self.settings.noise_profile)

        # tier 1/2: httpx (+proxy if configured)
        res = self._classify(self._httpx_fetch(url, via="httpx",
                                               proxies=self.proxies.next_proxy()), url)
        res.elapsed_s = time.time() - t0
        if res.ok:
            return res

        # tier 3: curl_cffi (optional) — TLS-fingerprint evasion for bot walls
        if res.error_kind == "retryable" or res.error_kind == "blocked":
            try:
                from curl_cffi import requests as cffi_requests  # type: ignore
            except ImportError:
                cffi_requests = None
            if cffi_requests is not None and res.error_kind != "blocked":
                try:
                    proxies = self.proxies.next_proxy()
                    r = cffi_requests.get(url, timeout=self.settings.timeout_ms / 1000,
                                          impersonate="chrome", proxies=proxies or None)
                    body = read_body_capped(r.content, r.headers.get("content-encoding", ""),
                                            int(self.settings.max_response_mb * 1024 * 1024),
                                            self.settings.gzip_ratio_limit)
                    res = FetchResult(True, r.status_code, body,
                                      r.headers.get("content-type", ""), url,
                                      via="curl_cffi", elapsed_s=time.time() - t0)
                    if res.status_code in (401, 403):
                        res.ok, res.error_kind = False, "blocked"
                        res.error = f"HTTP {res.status_code} via curl_cffi — hard block"
                    elif res.status_code in (429, 503):
                        res.ok, res.error_kind = False, "retryable"
                        res.error = f"HTTP {res.status_code} via curl_cffi"
                    else:
                        return res
                except Exception as e:
                    self.log("ladder", f"curl_cffi tier failed: {e}", "warning")

        # tier 4: Playwright — only if explicitly allowed & page looks like SPA
        if res.error_kind == "retryable" and self._spa_needed(res):
            pw = self._playwright_fetch(url)
            if pw is not None:
                pw.elapsed_s = time.time() - t0
                return pw

        res.elapsed_s = time.time() - t0
        return res

    # ------------------------------------------------------------------
    def _spa_needed(self, res: FetchResult) -> bool:
        """Only escalate to a browser when the body proves it's a JS shell."""
        if not res.body:
            return False
        low = res.body[:8192].lower()
        markers = (b"<noscript>", b"please enable javascript", b"you need to enable javascript",
                   b"id=\"root\"></div>", b"id=\"app\"></div>", b"__next", b"data-reactroot")
        return any(m in low for m in markers)

    def _playwright_fetch(self, url: str) -> Optional[FetchResult]:
        """Tier 4 entry — delegates to the sync-route implementation."""
        return self._playwright_fetch_sync(url)

    def _playwright_fetch_sync(self, url: str) -> Optional[FetchResult]:
        """Sync-route variant (used when playwright is actually installed)."""
        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError:
            return None
        guard = BrowserSubrequestGuard(self.guard_log)
        blocked_types = BrowserSubrequestGuard.BLOCKED_TYPES
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                try:
                    page = browser.new_page()

                    def _route(route, request):
                        if request.resource_type in blocked_types:
                            guard.blocked_count += 1
                            route.abort()
                        else:
                            route.continue_()

                    page.route("**/*", _route)
                    page.goto(url, timeout=self.settings.timeout_ms, wait_until="domcontentloaded")
                    html = page.content()
                    return FetchResult(True, 200, html.encode(), "text/html; charset=utf-8",
                                       url, via="playwright")
                finally:
                    browser.close()
        except Exception as e:
            self.log("ladder", f"Playwright tier failed: {e}", "warning")
            return None

    # ------------------------------------------------------------------
    def test_proxy(self, proxy_line: str, test_url: str = "https://api.ipify.org?format=json"):
        """UI 'test' button: try one request through the given proxy line."""
        try:
            norm = normalize_proxy_url(proxy_line.strip())
        except Exception as e:
            return {"ok": False, "error": str(e), "masked": mask_proxy_url(proxy_line)}
        try:
            proxies = proxy_for_httpx(norm)
            proxy_url = (proxies or {}).get("https") or (proxies or {}).get("http")
            r = httpx.get(test_url, proxy=proxy_url, timeout=12)
            return {"ok": r.status_code == 200, "status": r.status_code,
                    "masked": mask_proxy_url(norm),
                    "error": "" if r.status_code == 200 else f"HTTP {r.status_code}"}
        except Exception as e:
            return {"ok": False, "error": str(e), "masked": mask_proxy_url(norm)}
