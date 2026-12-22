"""Mandatory test group 4: RFC 9309 robots.txt compliance."""

from __future__ import annotations

from quant.core.security.robots import RobotsEngine, compile_rule, parse_robots_text, request_path

ROBOTS_TEXT = """
User-agent: *
Disallow: /private/
Allow: /private/public-page
Crawl-delay: 5

User-agent: BadBot
Disallow: /
"""


class TestRuleCompilation:
    def test_wildcard_and_anchor(self):
        rule = compile_rule("/*.pdf$")
        assert rule.regex.match("/docs/file.pdf")
        assert not rule.regex.match("/docs/file.pdf?v=2")

    def test_empty_pattern_never_matches(self):
        rule = compile_rule("")
        assert not rule.regex.match("/anything")

    def test_prefix_match_is_anchored(self):
        rule = compile_rule("/private")
        assert rule.regex.match("/private/secret")
        assert not rule.regex.match("/xprivate/y")  # not a prefix of the path


class TestParsing:
    def test_groups_and_rules(self):
        groups = parse_robots_text(ROBOTS_TEXT)
        assert len(groups) == 2
        assert groups[0].crawl_delay == 5.0
        assert groups[1].useragents == ["badbot"]

    def test_query_preserved_in_request_path(self):
        assert request_path("https://x.com/a/b?q=1#frag") == "/a/b?q=1"


class TestEngineDecisions:
    def _engine(self, mode="enforce") -> RobotsEngine:
        eng = RobotsEngine(mode=mode)
        eng.ingest("example.com", 200, ROBOTS_TEXT)
        return eng

    def test_disallow_enforced(self):
        eng = self._engine()
        d = eng.check("https://example.com/private/secret")
        assert d.allowed is False
        assert d.matched_rule == "/private/"

    def test_allow_beats_disallow_on_tie_specificity(self):
        # /private/public-page matches both rules; equal specificity -> Allow wins.
        eng = self._engine()
        d = eng.check("https://example.com/private/public-page")
        assert d.allowed is True
        assert d.matched_rule == "/private/public-page"

    def test_longest_match_wins(self):
        eng = RobotsEngine()
        eng.ingest(
            "long.com", 200,
            "User-agent: *\nDisallow: /a\nAllow: /a/b/c\n",
        )
        assert eng.check("https://long.com/a/b/c").allowed is True
        assert eng.check("https://long.com/a/b").allowed is False

    def test_crawl_delay_surfaced(self):
        eng = self._engine()
        d = eng.check("https://example.com/other")
        assert d.crawl_delay == 5.0

    def test_4xx_allows(self):
        eng = RobotsEngine()
        eng.ingest("err.com", 404, None)
        assert eng.check("https://err.com/anything").allowed is True

    def test_5xx_disallows(self):
        eng = RobotsEngine()
        eng.ingest("err.com", 503, None)
        assert eng.check("https://err.com/anything").allowed is False

    def test_audit_mode_never_blocks(self):
        eng = self._engine(mode="audit")
        d = eng.check("https://example.com/private/secret")
        assert d.allowed is True  # audit logs but allows
        assert d.mode == "audit"

    def test_enforce_not_fetched_refuses(self):
        eng = RobotsEngine(mode="enforce")
        assert eng.has("fresh.com") is False
        assert eng.check("https://fresh.com/x").allowed is False

    def test_ua_group_selection(self):
        eng = self._engine()
        # BadBot group disallows everything for that UA.
        d = eng.check("https://example.com/whatever", useragent="BadBot/1.0")
        assert d.allowed is False
