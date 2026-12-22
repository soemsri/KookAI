"""Central configuration. All tunables come from environment (.env), never hardcoded secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


# Noise profiles (per-domain pacing budget). Values are sane defaults; operators
# may override via profile config. quiet=polite, aggressive=fast but still bounded.
NOISE_PROFILES: dict[str, dict[str, float]] = {
    "quiet": {"max_global": 2, "max_per_host": 1, "hourly_budget": 200, "min_delay": 5.0, "jitter": 3.0},
    "balanced": {"max_global": 8, "max_per_host": 2, "hourly_budget": 1000, "min_delay": 1.0, "jitter": 2.0},
    "aggressive": {"max_global": 32, "max_per_host": 8, "hourly_budget": 5000, "min_delay": 0.2, "jitter": 0.5},
}


@dataclass(frozen=True)
class Settings:
    db_path: str = field(default_factory=lambda: _env("QUANT_DB_PATH", "./data/quant.db"))
    api_key: str = field(default_factory=lambda: _env("QUANT_API_KEY", ""))
    api_host: str = field(default_factory=lambda: _env("QUANT_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _env_int("QUANT_API_PORT", 8077))

    egress_mode: str = field(default_factory=lambda: _env("QUANT_EGRESS_MODE", "direct"))
    proxy_list: list[str] = field(default_factory=lambda: [p for p in _env("QUANT_PROXY_LIST").split(",") if p.strip()])
    tor_socks: str = field(default_factory=lambda: _env("QUANT_TOR_SOCKS", "socks5h://127.0.0.1:9050"))

    noise_profile: str = field(default_factory=lambda: _env("QUANT_NOISE_PROFILE", "balanced"))
    min_delay_ms: int = field(default_factory=lambda: _env_int("QUANT_MIN_DELAY_MS", 1000))
    max_jitter_ms: int = field(default_factory=lambda: _env_int("QUANT_MAX_JITTER_MS", 2000))

    max_response_bytes: int = field(default_factory=lambda: _env_int("QUANT_MAX_RESPONSE_BYTES", 10 * 1024 * 1024))
    max_decompress_ratio: float = field(default_factory=lambda: float(_env("QUANT_MAX_DECOMPRESS_RATIO", "50") or 50))

    robots_mode: str = field(default_factory=lambda: _env("QUANT_ROBOTS_MODE", "enforce"))

    # SANDBOX ONLY - allows loopback/private targets for the local mock server.
    # Never enable in production; enforced + logged at startup when on.
    sandbox_allow_loopback: bool = field(default_factory=lambda: _env_bool("QUANT_SANDBOX_ALLOW_LOOPBACK", False))

    lease_seconds: int = 30
    max_redirect_hops: int = 5
    request_timeout_seconds: float = 20.0

    def profile(self) -> dict[str, float]:
        return NOISE_PROFILES.get(self.noise_profile, NOISE_PROFILES["balanced"])

    def ensure_dirs(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings()
    return _settings
