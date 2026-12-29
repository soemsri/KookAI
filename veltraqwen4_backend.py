"""Optional Veltra Qwen4 CPU endpoint for KookAI.

Veltra serves Qwen4-35B-A3B through an OpenAI-compatible HTTP API on loopback
(default ``http://127.0.0.1:8099/v1``) with OpenAI tool calling and optional
vision sidecar support (``qwen4-35b-a3b.visual.vlt``).  Models from this
endpoint are exposed through the existing ``local`` catalog provider and tagged
with the non-secret ``local_endpoint: "veltraqwen4"`` field, so installed
mobile clients list and chat with them without a catalog schema change.

The endpoint is deliberately independent from FastAPI and process state so
command construction and discovery remain easy to test.  Discovery never
raises: a disabled or unreachable server simply yields ``[]`` so the primary
local endpoint, the DGX endpoint and cloud providers keep working.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from local_backend import clear_discovery_cache, discover_local_models, normalize_base_url

LOCAL_ENDPOINT_ID = "veltraqwen4"
DEFAULT_URL = "http://127.0.0.1:8099/v1"

ENV_ENABLED = "KOOKAI_VELTRAQWEN4_ENABLED"
ENV_URL = "KOOKAI_VELTRAQWEN4_URL"
ENV_API_KEY = "KOOKAI_VELTRAQWEN4_API_KEY"
ENV_HARNESS = "KOOKAI_VELTRAQWEN4_HARNESS"
ENV_VISION = "KOOKAI_VELTRAQWEN4_VISION"
ENV_DSH_OVERRIDE_PREFIX = "KOOKAI_VELTRAQWEN4_DSH_"

TRUTHY_VALUES = {"1", "true", "yes", "on"}
FALSY_VALUES = {"0", "false", "no", "off", "none", "direct"}

DESCRIPTION_HARNESS = "Local LLM \u00b7 Veltra Qwen4 (CPU) \u2022 DeepSeek Harness \u2022 workspace tools"
DESCRIPTION_DIRECT = "Local LLM \u00b7 Veltra Qwen4 (CPU) \u2022 direct chat"
DESCRIPTION = DESCRIPTION_HARNESS

# Per-endpoint DeepSeek Harness defaults tuned for Veltra Qwen4 (32K ctx, CPU).
DSH_DEFAULTS: dict[str, str] = {
    "KOOKAI_DSH_CONTEXT_WINDOW": "32768",
    "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "6144",
    "KOOKAI_DSH_TIMEOUT_MS": "1800000",
    "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS": "1800000",
    "KOOKAI_DSH_RETRY_MAX_RETRIES": "1",
    "KOOKAI_DSH_MAX_REQUEST_IMAGES": "8",
    "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES": "10485760",
    "KOOKAI_DSH_LITE_HARNESS": "1",
    "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.70",
    "KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS": "4096",
    "KOOKAI_DSH_COMPACTION_RETAIN_RATIO": "0.25",
    "KOOKAI_DSH_COMPACTION_MAX_TOKENS": "2048",
    "KOOKAI_DSH_COMPACTION_MAX_RETRIES": "2",
    "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS": "8192",
    "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS": "4096",
    "KOOKAI_DSH_TOOL_PRUNE_TAIL_CHARS": "1024",
    "KOOKAI_DSH_SPILL_MAX_INLINE_TOKENS": "4096",
}


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, "") or "").strip() or default


def enabled() -> bool:
    return _env(ENV_ENABLED).lower() in TRUTHY_VALUES


def use_harness() -> bool:
    """Return True when Veltra Qwen4 should route through the local tool harness (default: True)."""
    return _env(ENV_HARNESS, "dsh").lower() not in FALSY_VALUES


def vision_enabled() -> bool:
    """Return True when the Veltra Qwen4 vision sidecar is advertised (default: True)."""
    return _env(ENV_VISION, "1").lower() not in FALSY_VALUES


def base_url() -> str:
    """Return the normalized Veltra endpoint URL (raises ValueError if invalid)."""
    return normalize_base_url(_env(ENV_URL, DEFAULT_URL))


def api_key() -> str:
    return _env(ENV_API_KEY)


def _dsh_override_key(generic_key: str) -> str:
    return ENV_DSH_OVERRIDE_PREFIX + generic_key.removeprefix("KOOKAI_DSH_")


def dsh_env(base: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build the DeepSeek Harness settings env for the Veltra Qwen4 endpoint.

    Veltra defaults override ambient ``KOOKAI_DSH_*`` values (which may be tuned
    for the primary GPU endpoint). Explicit ``KOOKAI_VELTRAQWEN4_DSH_*`` keys
    win over the defaults.
    """
    source = dict(os.environ if base is None else base)
    merged = dict(source)
    for generic_key, default in DSH_DEFAULTS.items():
        override = str(source.get(_dsh_override_key(generic_key), "") or "").strip()
        merged[generic_key] = override or default
    for key, value in source.items():
        if key.startswith(ENV_DSH_OVERRIDE_PREFIX):
            suffix = key[len(ENV_DSH_OVERRIDE_PREFIX):]
            if suffix:
                merged["KOOKAI_DSH_" + suffix] = value
    return merged


def _normalise_entry(model: dict) -> dict:
    item = dict(model)
    item["description"] = DESCRIPTION_HARNESS if use_harness() else DESCRIPTION_DIRECT
    capabilities = dict(item.get("capabilities") or {})
    # The Veltra launcher fixes thinking off (--thinking 0); vision is served
    # via the lazy qwen4-35b-a3b.visual.vlt sidecar when enabled.
    capabilities.update(
        {
            "effort": [],
            "speed": [],
            "thinking": False,
            "thinking_required": False,
            "vision": vision_enabled(),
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
