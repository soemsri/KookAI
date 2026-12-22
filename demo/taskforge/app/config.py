"""Application settings.

Defaults are relative to this package so the app never writes outside
``demo/taskforge/`` regardless of the current working directory.
Every setting can be overridden with a ``TASKFORGE_``-prefixed env var.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent          # .../demo/taskforge/app
PROJECT_DIR = PACKAGE_DIR.parent                       # .../demo/taskforge


@dataclass
class Settings:
    jwt_secret: str = field(
        default_factory=lambda: os.environ.get(
            "TASKFORGE_JWT_SECRET", "dev-secret-change-me-0123456789abcdef"
        )
    )
    jwt_algorithm: str = "HS256"
    token_ttl_minutes: int = 60 * 12
    database_url: str = field(
        default_factory=lambda: os.environ.get(
            "TASKFORGE_DATABASE_URL",
            f"sqlite:///{PROJECT_DIR / 'taskforge.db'}",
        )
    )
    log_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("TASKFORGE_LOG_DIR", str(PROJECT_DIR / "logs"))
        )
    )
    # Token-bucket rate limit: requests per minute per client IP.
    rate_limit_per_minute: int = field(
        default_factory=lambda: int(os.environ.get("TASKFORGE_RATE_LIMIT_PER_MIN", "60"))
    )
    # Paths excluded from rate limiting (probes / ops endpoints).
    rate_limit_exempt_paths: tuple[str, ...] = ("/health", "/metrics")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()