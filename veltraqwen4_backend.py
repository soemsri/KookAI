"""Optional Veltra Qwen4 CPU endpoint for KookAI.

Veltra serves Qwen4-35B-A3B through an OpenAI-compatible HTTP API on loopback
(default ``http://127.0.0.1:8099/v1``).  Models from this endpoint are exposed
through the existing ``local`` catalog provider and tagged with the non-secret
``local_endpoint: "veltraqwen4"`` field, so installed mobile clients list and
chat with them without a catalog schema change.

The endpoint is deliberately independent from FastAPI and process state so
command construction and discovery remain easy to test.  Discovery never
raises: a disabled or unreachable server simply yields ``[]`` so the primary
local endpoint, the DGX endpoint and cloud providers keep working.
"""
from __future__ import annotations

import logging
import os

from local_backend import clear_discovery_cache, discover_local_models, normalize_base_url

LOCAL_ENDPOINT_ID = "veltraqwen4"
DEFAULT_URL = "http://127.0.0.1:8099/v1"

ENV_ENABLED = "KOOKAI_VELTRAQWEN4_ENABLED"
ENV_URL = "KOOKAI_VELTRAQWEN4_URL"
ENV_API_KEY = "KOOKAI_VELTRAQWEN4_API_KEY"

TRUTHY_VALUES = {"1", "true", "yes", "on"}
DESCRIPTION = "Local LLM \u00b7 Veltra Qwen4 (CPU) \u2022 direct chat"


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, "") or "").strip() or default


def enabled() -> bool:
    return _env(ENV_ENABLED).lower() in TRUTHY_VALUES


def base_url() -> str:
    """Return the normalized Veltra endpoint URL (raises ValueError if invalid)."""
    return normalize_base_url(_env(ENV_URL, DEFAULT_URL))


def api_key() -> str:
    return _env(ENV_API_KEY)


def _normalise_entry(model: dict) -> dict:
    item = dict(model)
    item["description"] = DESCRIPTION
    capabilities = dict(item.get("capabilities") or {})
    # The Veltra launcher fixes thinking off (--thinking 0) and the converted
    # text-only Qwen4 file has no vision tower; advertise only what is true.
    capabilities.update(
        {
            "effort": [],
            "speed": [],
            "thinking": False,
            "thinking_required": False,
            "vision": False,
        }
    )
    item["capabilities"] = capabilities
    return item


def discover_models(force: bool = False, wait_seconds: float = 0.0) -> list[dict]:
    """Return local catalog entries advertised by the Veltra endpoint."""
    del wait_seconds  # local HTTP: discovery is immediate
    if not enabled():
        return []
    try:
        url = base_url()
    except ValueError as exc:
        logging.warning("Veltra Qwen4 endpoint URL is invalid: %s", exc)
        return []
    try:
        models = discover_local_models(
            force=force,
            base_url=url,
            api_key=api_key(),
            endpoint=LOCAL_ENDPOINT_ID,
        )
    except Exception as exc:  # discovery must never break the catalog
        logging.warning("Veltra Qwen4 model discovery failed: %s", exc)
        return []
    return [
        _normalise_entry(model)
        for model in (models or ())
        if isinstance(model, dict)
    ]


def notify_env_changed() -> None:
    """Forget cached discovery after a local ``.env`` reload."""
    try:
        clear_discovery_cache()
    except Exception:
        pass
