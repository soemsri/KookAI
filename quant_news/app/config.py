"""Settings model + persistence.

Rule: settings edited in the UI apply to NEW runs only. The engine snapshots
the settings into `runs.config_json` when a run starts and never re-reads the
live settings mid-run.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Literal, Optional
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field


class ProxySettings(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = False
    mode: Literal["auto_public", "custom"] = "custom"
    # raw user-supplied lines; may contain credentials — always masked in UI/logs
    proxies: list[str] = Field(default_factory=list)
    # where auto_public fetches its list (best-effort; falls back to direct)
    auto_public_url: str = "https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/http.txt"


class CrawlerSettings(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    # operator pacing (counted AFTER each request completes)
    delay_ms: int = Field(800, ge=0, le=120_000)
    jitter_ms: int = Field(300, ge=0, le=60_000)
    timeout_ms: int = Field(15_000, ge=1_000, le=300_000)
    max_retries: int = Field(2, ge=0, le=10)
    robots_policy: Literal["enforce", "audit"] = "enforce"
    # run mode
    mode: Literal["once", "continuous"] = "once"
    rescan_minutes: int = Field(60, ge=1, le=24 * 60)
    # worker pool
    workers: int = Field(2, ge=1, le=8)
    noise_profile: Literal["quiet", "balanced", "aggressive"] = "balanced"
    # response safety
    max_response_mb: float = Field(10.0, gt=0, le=100)
    gzip_ratio_limit: int = Field(50, ge=2, le=1000)  # decompressed/compressed cap
    # sandbox: allow loopback targets (mock server). MUST stay False in prod.
    sandbox_allow_loopback: bool = False
    proxy: ProxySettings = Field(default_factory=ProxySettings)


# ------------------------------------------------------------- proxy utils

_USERINFO_RE = re.compile(r"^(\w+://)([^@/]+)@(.+)$")


def mask_proxy_url(url: str) -> str:
    """Hide credentials: http://user:pass@host → http://***:***@host."""
    m = _USERINFO_RE.match(url.strip())
    if not m:
        return url.strip()
    scheme, _creds, rest = m.groups()
    return f"{scheme}***:***@{rest}"


def normalize_proxy_url(url: str) -> str:
    """Force remote DNS for SOCKS5 (DNS-leak guard): socks5:// → socks5h://.

    Also normalizes the bare `socks5` scheme spelling and keeps credentials.
    """
    u = url.strip()
    if u.lower().startswith("socks5://"):
        u = "socks5h://" + u[len("socks5://"):]
    return u


def proxy_for_httpx(url: str) -> Optional[dict]:
    """Convert a proxy line into an httpx `proxies`/`mounts`-style dict."""
    u = normalize_proxy_url(url)
    if not u:
        return None
    parts = urlsplit(u)
    if parts.scheme not in ("http", "https", "socks5", "socks5h"):
        raise ValueError(f"unsupported proxy scheme: {parts.scheme!r}")
    return {"http": u, "https": u}


# ------------------------------------------------------------- store (DB)

DEFAULTS = CrawlerSettings()


class SettingsStore:
    """Thread-safe JSON settings persisted in the SQLite `settings` table."""

    KEY = "app_settings"

    def __init__(self, db):
        self._db = db
        self._lock = threading.RLock()

    def get(self) -> CrawlerSettings:
        with self._lock:
            row = self._db.query_one(
                "SELECT value FROM settings WHERE key = ?", (self.KEY,)
            )
        if not row:
            return DEFAULTS.model_copy(deep=True)
        try:
            return CrawlerSettings.model_validate(json.loads(row["value"]))
        except Exception:
            return DEFAULTS.model_copy(deep=True)

    def save(self, s: CrawlerSettings) -> CrawlerSettings:
        with self._lock:
            self._db.execute(
                "INSERT INTO settings(key, value, updated_at) VALUES(?,?,datetime('now')) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (self.KEY, s.model_dump_json()),
            )
            self._db.commit()
        return s

    def snapshot_for_run(self) -> dict:
        """Frozen copy handed to a run; mid-run edits never touch this."""
        return json.loads(self.get().model_dump_json())