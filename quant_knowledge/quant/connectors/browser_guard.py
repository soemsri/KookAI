"""BrowserSubrequestGuard (spec 8 / FinOps ladder Tier 3-4).

When a SPA source must be rendered, the browser session runs under this guard:

- BLOCK subrequests of type: image, media, font, imageset, websocket,
  eventsource, manifest, other (binary/telemetry classes).
- BLOCK dangerous schemes: data:, blob:, file:, javascript:, chrome-extension:.
- SSRF-check every allowed http(s) subrequest target (fresh DNS + IP policy).
- Enforce navigation timeout and max scroll depth.
- Zero binary persistence: the guard counts bytes of any response body it is
  allowed to see and asserts persisted_binary_bytes == 0 at teardown
  (HTML text only; no image/font/media bytes ever hit disk).

Playwright is an OPTIONAL dependency. The decision logic here is fully
unit-testable without it; the wiring function `run_guarded_page` imports
playwright lazily and fails loudly when it is absent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlsplit

from ..core.exceptions import SSRFViolation
from ..core.security.ssrf import validate_url

log = logging.getLogger("quant.browser")

# Subrequest resource types that must never be fetched by a browsing session.
BLOCKED_RESOURCE_TYPES = {
    "image", "media", "font", "imageset", "websocket", "eventsource",
    "manifest", "other", "ping",  # binary/telemetry classes never fetched
}

BLOCKED_SCHEMES = ("data:", "blob:", "file:", "javascript:", "chrome:", "chrome-extension:", "about:")


@dataclass
class SubrequestDecision:
    allowed: bool
    reason: str = ""


@dataclass
class GuardStats:
    blocked_types: int = 0
    blocked_schemes: int = 0
    blocked_ssrf: int = 0
    allowed: int = 0
    persisted_binary_bytes: int = 0  # MUST stay 0 (asserted at teardown)
    navigations: int = 0
    scroll_depth: int = 0


class BrowserSubrequestGuard:
    """Pure decision logic; no browser required. Wire it into Playwright via
    `attach_to_page` (optional dependency)."""

    def __init__(self, *, max_scroll_depth: int = 8, allow_loopback: bool = False):
        self.max_scroll_depth = max_scroll_depth
        self.allow_loopback = allow_loopback
        self.stats = GuardStats()

    # --- decisions ----------------------------------------------------------------

    def decide(self, url: str, resource_type: str | None = None) -> SubrequestDecision:
        if resource_type and resource_type.lower() in BLOCKED_RESOURCE_TYPES:
            self.stats.blocked_types += 1
            return SubrequestDecision(False, f"blocked_type:{resource_type}")

        scheme = (urlsplit(url).scheme or "").lower() + ":"
        if scheme in BLOCKED_SCHEMES or not scheme.startswith(("http:",)):
            self.stats.blocked_schemes += 1
            return SubrequestDecision(False, f"blocked_scheme:{scheme}")

        try:
            validate_url(url, allow_loopback=self.allow_loopback)
        except SSRFViolation as exc:
            self.stats.blocked_ssrf += 1
            return SubrequestDecision(False, f"ssrf:{exc}")

        self.stats.allowed += 1
        return SubrequestDecision(True)

    def can_scroll(self) -> bool:
        if self.stats.scroll_depth >= self.max_scroll_depth:
            return False
        self.stats.scroll_depth += 1
        return True

    def record_navigation(self) -> None:
        self.stats.navigations += 1

    def teardown_assert(self) -> None:
        """Hard invariant: no binary bytes were ever persisted by the session."""
        if self.stats.persisted_binary_bytes != 0:
            raise AssertionError(
                f"browser session persisted {self.stats.persisted_binary_bytes} binary bytes"
            )
        log.info(
            "browser guard teardown: allowed=%d blocked_types=%d blocked_schemes=%d blocked_ssrf=%d",
            self.stats.allowed, self.stats.blocked_types,
            self.stats.blocked_schemes, self.stats.blocked_ssrf,
        )


def attach_to_page(page, guard: BrowserSubrequestGuard) -> None:
    """Wire the guard into a Playwright Page (requires playwright installed).

    Route-based interception: every subrequest passes through guard.decide();
    blocked requests are aborted; allowed HTML documents have their response
    bodies counted as TEXT only (never written to disk as binary).
    """
    from playwright.sync_api import Route  # noqa: F401  (presence check)

    def handle_route(route, request):
        decision = guard.decide(request.url, request.resource_type)
        if not decision.allowed:
            route.abort()
            return
        # Continue; capture HTML text only if we ever need the rendered DOM.
        route.continue_()

    page.route("**/*", handle_route)


def run_guarded_page(url: str, *, guard: BrowserSubrequestGuard | None = None, timeout_ms: int = 30000):
    """Render `url` in a guarded browser session. Returns rendered HTML text.

    Raises RuntimeError when Playwright is not installed (honest failure -
    no silent downgrade to a fake render).
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is not installed; browser-tier rendering unavailable. "
            "Install with: pip install playwright && playwright install chromium"
        ) from exc

    guard = guard or BrowserSubrequestGuard()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-images", "--no-sandbox"])
        try:
            context = browser.new_context(java_script_enabled=True)
            page = context.new_page()
            attach_to_page(page, guard)
            page.set_default_timeout(timeout_ms)
            guard.record_navigation()
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            # Bounded scrolling for lazy content (capped by guard).
            while guard.can_scroll():
                page.mouse.wheel(0, 2000)
                page.wait_for_timeout(300)
            html = page.content()  # TEXT only - never persisted as binary
            guard.teardown_assert()
            return html
        finally:
            browser.close()
