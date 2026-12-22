"""Per-domain rate limiter, operator pacing, noise profiles, domain cooldowns.

- Noise profiles (quiet/balanced/aggressive) bound max_global, max_per_host,
  hourly_budget.
- Operator pacing: after a request to a domain COMPLETES, the next request to
  that domain waits `min_delay + random_jitter`. Parallel workers may run
  across domains; same-domain requests queue politely (spec 4.5).
- 429/503 trigger a domain backpressure cooldown + proxy rotation hint.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass
class HostState:
    in_flight: int = 0
    next_allowed: float = 0.0  # monotonic clock
    hourly_count: int = 0
    hour_started: float = field(default_factory=time.monotonic)
    cooldown_until: float = 0.0


class DomainRateLimiter:
    def __init__(self, profile: dict[str, float], jitter_random: random.Random | None = None):
        self.max_global = int(profile.get("max_global", 8))
        self.max_per_host = int(profile.get("max_per_host", 2))
        self.hourly_budget = int(profile.get("hourly_budget", 1000))
        self.min_delay = float(profile.get("min_delay", 1.0))
        self.jitter = float(profile.get("jitter", 2.0))
        self._hosts: dict[str, HostState] = {}
        self._global_in_flight = 0
        self._lock = threading.Lock()
        self._rng = jitter_random or random.Random()

    @property
    def global_in_flight(self) -> int:
        with self._lock:
            return self._global_in_flight

    def host(self, url: str) -> str:
        return (urlsplit(url).hostname or "").lower()

    def acquire(self, url: str, timeout: float = 120.0) -> bool:
        """Block until the domain (and global) budget allows a request.

        Returns False if `timeout` elapses (caller should defer the job).
        """
        host = self.host(url)
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                self._roll_hour(host)
                hs = self._hosts.setdefault(host, HostState())
                now = time.monotonic()
                pacing_ok = now >= hs.next_allowed
                if pacing_ok and now >= hs.cooldown_until and hs.in_flight < self.max_per_host:
                    if self._global_in_flight < self.max_global:
                        if hs.hourly_count < self.hourly_budget:
                            hs.in_flight += 1
                            self._global_in_flight += 1
                            return True
                        # hourly budget exhausted: wait until the hour rolls
                        wait = max(0.05, 3600.0 - (now - hs.hour_started))
                    else:
                        wait = 0.05
                elif not pacing_ok:
                    wait = max(0.05, hs.next_allowed - now)
                elif now >= hs.cooldown_until:
                    wait = 0.05
                else:
                    wait = max(0.05, hs.cooldown_until - now)
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(wait, 0.25))

    def release(self, url: str, *, pacing: bool = True) -> None:
        """Finish a request. Applies operator pacing: next same-host request waits
        min_delay + random jitter AFTER this one completed."""
        host = self.host(url)
        with self._lock:
            hs = self._hosts.setdefault(host, HostState())
            hs.in_flight = max(0, hs.in_flight - 1)
            self._global_in_flight = max(0, self._global_in_flight - 1)
            hs.hourly_count += 1
            if pacing:
                delay = self.min_delay + self._rng.uniform(0, self.jitter)
                hs.next_allowed = max(hs.next_allowed, time.monotonic() + delay)

    def cooldown(self, url: str, seconds: float) -> None:
        """Domain backpressure: stop hitting this host for `seconds` (429/503)."""
        host = self.host(url)
        with self._lock:
            hs = self._hosts.setdefault(host, HostState())
            hs.cooldown_until = max(hs.cooldown_until, time.monotonic() + seconds)

    def _roll_hour(self, host: str) -> None:
        hs = self._hosts.get(host)
        now = time.monotonic()
        if hs and now - hs.hour_started >= 3600.0:
            hs.hour_started = now
            hs.hourly_count = 0

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {
                host: {
                    "in_flight": hs.in_flight,
                    "hourly_count": hs.hourly_count,
                    "cooldown_remaining": max(0.0, hs.cooldown_until - time.monotonic()),
                }
                for host, hs in self._hosts.items()
            }
