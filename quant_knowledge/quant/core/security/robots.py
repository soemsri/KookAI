"""RFC 9309 robots.txt compliance engine (spec section 7.4).

- Longest-match precedence; on equal specificity Allow wins the tie.
- Wildcard `*` (matches any chars incl. `/`) and end-anchor `$`.
- Query string preserved during matching (match against path+query).
- Crawl-delay honored; TTL cache per host.
- Fetch status semantics: 2xx = parse; 4xx = unavailable -> ALLOW everything;
  5xx = unreachable -> DISALLOW everything (conservative fail-safe).
- Modes: `enforce` (block disallowed) or `audit` (log, never block). Every
  decision is written to the audit log.
"""

from __future__ import annotations

import contextlib
import logging
import re
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

log = logging.getLogger("quant.robots")


@dataclass(frozen=True)
class Rule:
    kind: str  # "allow" | "disallow"
    pattern: str
    regex: re.Pattern[str]


def compile_rule(pattern: str) -> Rule:
    """Convert an robots.txt path pattern to an anchored (prefix-match) regex.

    `*` matches any sequence (including `/`); a trailing `$` anchors the end.
    """
    if pattern == "":
        # Empty pattern never matches a URI (empty Disallow means "allow all"
        # and is handled by the parser skipping it).
        return Rule(kind="allow", pattern="", regex=re.compile(r"(?!)"))
    segments = pattern.split("*")
    end_anchor = False
    if segments[-1].endswith("$"):
        end_anchor = True
        segments[-1] = segments[-1][:-1]
    rx = ""
    for i, seg in enumerate(segments):
        rx += re.escape(seg)
        if i < len(segments) - 1:
            rx += ".*"
    if end_anchor:
        rx += "$"
    return Rule(kind="allow", pattern=pattern, regex=re.compile(rx))


@dataclass
class RuleGroup:
    useragents: list[str]
    rules: list[tuple[str, Rule]]
    crawl_delay: float | None = None


def parse_robots_text(text: str) -> list[RuleGroup]:
    groups: list[RuleGroup] = []
    current: RuleGroup | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        field_name, _, value = line.partition(":")
        field_name = field_name.strip().lower()
        value = value.strip()
        if field_name == "user-agent":
            if current is None or current.rules:
                current = RuleGroup(useragents=[], rules=[])
                groups.append(current)
            current.useragents.append(value.lower() or "*")
        elif current is None:
            continue
        elif field_name in ("allow", "disallow"):
            kind = "allow" if field_name == "allow" else "disallow"
            if value == "" and kind == "disallow":
                continue  # empty Disallow = allow everything
            current.rules.append((kind, compile_rule(value)))
        elif field_name == "crawl-delay" and current is not None:
            with contextlib.suppress(ValueError):
                current.crawl_delay = float(value)
    return groups


def _group_matches_ua(group: RuleGroup, useragent: str) -> bool:
    ua = (useragent or "*").lower()
    return any(agent == "*" or (agent and ua.startswith(agent)) for agent in group.useragents)


def request_path(url: str) -> str:
    """Path + query: RFC 9309 keeps the query as part of the match target."""
    parts = urlsplit(url)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return path


@dataclass
class RobotsDecision:
    allowed: bool
    matched_rule: str | None
    crawl_delay: float | None
    mode: str
    source_status: str


class RobotsEngine:
    def __init__(self, mode: str = "enforce", ttl_seconds: float = 86400.0):
        if mode not in ("enforce", "audit"):
            raise ValueError("robots mode must be 'enforce' or 'audit'")
        self.mode = mode
        self.ttl = ttl_seconds
        # host -> (fetched_at, groups|None, status_tag)
        self._cache: dict[str, tuple[float, list[RuleGroup] | None, str]] = {}

    def ingest(self, host: str, status: int, text: str | None) -> None:
        """Store a fetched robots.txt with RFC 9309 status semantics."""
        if 200 <= status < 300:
            self._cache[host] = (time.monotonic(), parse_robots_text(text or ""), "parsed")
        elif 400 <= status < 500:
            self._cache[host] = (time.monotonic(), None, "unavailable_4xx_allow")
        else:
            self._cache[host] = (time.monotonic(), None, "unreachable_5xx_disallow")

    def _get(self, host: str) -> tuple[list[RuleGroup] | None, str]:
        entry = self._cache.get(host)
        if entry and time.monotonic() - entry[0] < self.ttl:
            return entry[1], entry[2]
        return None, "not_fetched"

    def has(self, host: str) -> bool:
        """True when a fresh (non-expired) robots.txt entry exists for host."""
        return self._get(host)[1] != "not_fetched"

    def check(self, url: str, useragent: str = "*", host: str | None = None) -> RobotsDecision:
        host = host or (urlsplit(url).hostname or "").lower()
        groups, status_tag = self._get(host)

        if status_tag == "unavailable_4xx_allow":
            return self._decide(url, True, None, None, "robots_unavailable_4xx_allow")
        if status_tag == "unreachable_5xx_disallow":
            return self._decide(url, False, None, None, "robots_unreachable_5xx_disallow")
        if status_tag == "not_fetched":
            # Fail-safe: enforce mode REFUSES until robots.txt has been fetched
            # and ingested (http_client._ensure_robots guarantees this on the
            # production path); audit mode allows and logs.
            if self.mode == "enforce":
                return self._decide(url, False, None, None, "robots_not_fetched")
            return self._decide(url, True, None, None, "robots_not_fetched")

        assert groups is not None
        path = request_path(url)
        best: tuple[int, str, Rule] | None = None  # (specificity, kind, rule)
        crawl_delay: float | None = None
        for group in groups:
            if not _group_matches_ua(group, useragent):
                continue
            if group.crawl_delay is not None:
                crawl_delay = group.crawl_delay
            for kind, rule in group.rules:
                if not rule.pattern:
                    continue
                if rule.regex.match(path):
                    spec = len(rule.pattern.replace("*", "").replace("$", ""))
                    if best is None or spec > best[0] or (spec == best[0] and kind == "allow"):
                        best = (spec, kind, rule)

        if best is None:
            return self._decide(url, True, None, crawl_delay, "no_matching_rule")
        _spec, kind, rule = best
        return self._decide(url, kind == "allow", rule.pattern, crawl_delay, f"matched_{kind}")

    def _decide(self, url: str, allowed: bool, pattern: str | None, delay: float | None, why: str) -> RobotsDecision:
        effective = allowed or self.mode == "audit"
        decision = RobotsDecision(
            allowed=effective,
            matched_rule=pattern,
            crawl_delay=delay,
            mode=self.mode,
            source_status=why,
        )
        log.info(
            "robots decision url=%s allowed=%s mode=%s rule=%s why=%s",
            url,
            effective,
            self.mode,
            pattern,
            why,
            extra={"event": "robots_decision", "url": url, "allowed": effective, "mode": self.mode},
        )
        return decision
