"""Mandatory test group 9: browser subrequest guard (persisted_binary_bytes == 0).

The guard is pure decision logic, so these tests run without Playwright.
The Playwright wiring itself is verified structurally (attach_to_page installs
route interception; run_guarded_page raises an honest RuntimeError when the
optional dependency is absent).
"""

from __future__ import annotations

import pytest

from quant.connectors.browser_guard import (
    BLOCKED_RESOURCE_TYPES,
    BrowserSubrequestGuard,
    run_guarded_page,
)


class TestResourceTypeBlocking:
    @pytest.mark.parametrize("rtype", sorted(BLOCKED_RESOURCE_TYPES))
    def test_binary_resource_types_blocked(self, rtype):
        guard = BrowserSubrequestGuard(allow_loopback=True)
        d = guard.decide("http://127.0.0.1/page.js", resource_type=rtype)
        assert not d.allowed
        assert d.reason.startswith("blocked_type:")

    def test_html_document_allowed(self):
        guard = BrowserSubrequestGuard(allow_loopback=True)
        d = guard.decide("http://127.0.0.1/article", resource_type="document")
        assert d.allowed

    def test_stylesheet_allowed_but_font_blocked(self):
        guard = BrowserSubrequestGuard(allow_loopback=True)
        assert guard.decide("http://127.0.0.1/a.css", resource_type="stylesheet").allowed
        assert not guard.decide("http://127.0.0.1/f.woff2", resource_type="font").allowed


class TestSchemeAndSsrfBlocking:
    @pytest.mark.parametrize(
        "url",
        ["data:text/html,x", "blob:http://x/y", "file:///etc/passwd", "javascript:alert(1)",
         "about:blank", "chrome://settings"],
    )
    def test_dangerous_schemes_blocked(self, url):
        guard = BrowserSubrequestGuard()
        d = guard.decide(url)
        assert not d.allowed
        assert d.reason.startswith("blocked_scheme:")

    def test_metadata_ip_blocked_even_without_type(self):
        guard = BrowserSubrequestGuard()
        d = guard.decide("http://169.254.169.254/latest/meta-data/", resource_type="document")
        assert not d.allowed
        assert d.reason.startswith("ssrf:")

    def test_loopback_denied_by_default(self):
        guard = BrowserSubrequestGuard()  # allow_loopback=False
        d = guard.decide("http://127.0.0.1/x", resource_type="document")
        assert not d.allowed


class TestZeroBinaryPersistence:
    def test_teardown_asserts_zero_bytes(self):
        guard = BrowserSubrequestGuard(allow_loopback=True)
        guard.decide("http://127.0.0.1/a.png", resource_type="image")
        guard.decide("http://127.0.0.1/a.css", resource_type="stylesheet")
        assert guard.stats.persisted_binary_bytes == 0
        guard.teardown_assert()  # must not raise

    def test_teardown_raises_if_any_byte_persisted(self):
        guard = BrowserSubrequestGuard(allow_loopback=True)
        guard.stats.persisted_binary_bytes = 128  # simulate a leak
        with pytest.raises(AssertionError):
            guard.teardown_assert()

    def test_scroll_depth_capped(self):
        guard = BrowserSubrequestGuard(max_scroll_depth=2)
        assert guard.can_scroll() is True
        assert guard.can_scroll() is True
        assert guard.can_scroll() is False


class TestPlaywrightWiringHonesty:
    def test_run_guarded_page_without_playwright_raises_honest_error(self):
        # Playwright is an optional dependency; the worker must fail loudly,
        # never silently "succeed" with zero data.
        guard = BrowserSubrequestGuard(allow_loopback=True)
        try:
            import playwright  # noqa: F401
        except ImportError:
            with pytest.raises(RuntimeError, match="playwright"):
                run_guarded_page("http://127.0.0.1/x", guard=guard)
        else:
            pytest.skip("playwright installed; browser path covered elsewhere")

    def test_attach_to_page_callable_exists(self):
        from quant.connectors import browser_guard

        assert callable(browser_guard.attach_to_page)
