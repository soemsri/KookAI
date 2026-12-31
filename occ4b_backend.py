"""Optional OCC-4B local llama.cpp endpoint for KookAI.

OCC-4B (`occ-ai/OCC-4B`, Apache 2.0) is an agentic vision-language model
post-trained from Qwen3.5-4B with 262K native context, OpenAI tool calling,
instruct + thinking modes (`chat_template_kwargs: {"enable_thinking": ...}`),
and vision support (`mmproj-OCC-4B-F16.gguf`).

When served via `llama-server` on loopback (default `http://127.0.0.1:8098/v1`),
models from this endpoint are exposed under the existing `local` catalog
provider and tagged with `local_endpoint: "occ4b"`, so Web and Mobile clients
list and chat with them without a catalog schema change or failover regression.

Discovery never raises: a disabled or unreachable server simply yields `[]` so
the primary local endpoint, DGX 1214, Veltra Qwen4, and cloud providers keep
working normally.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from local_backend import clear_discovery_cache, discover_local_models, normalize_base_url

LOCAL_ENDPOINT_ID = "occ4b"
DEFAULT_URL = "http://127.0.0.1:8098/v1"

ENV_ENABLED = "KOOKAI_OCC4B_ENABLED"
ENV_URL = "KOOKAI_OCC4B_URL"
ENV_API_KEY = "KOOKAI_OCC4B_API_KEY"
ENV_HARNESS = "KOOKAI_OCC4B_HARNESS"
ENV_VISION = "KOOKAI_OCC4B_VISION"
ENV_THINKING = "KOOKAI_OCC4B_THINKING"
ENV_DSH_OVERRIDE_PREFIX = "KOOKAI_OCC4B_DSH_"

TRUTHY_VALUES = {"1", "true", "yes", "on"}
FALSY_VALUES = {"0", "false", "no", "off", "none", "direct"}

DESCRIPTION_HARNESS = "Local LLM \u00b7 OCC-4B (GPU) \u2022 DeepSeek Harness \u2022 workspace tools"
DESCRIPTION_DIRECT = "Local LLM \u00b7 OCC-4B (GPU) \u2022 direct chat"
DESCRIPTION = DESCRIPTION_HARNESS

# Per-endpoint DeepSeek Harness defaults tuned for OCC-4B on 4-8 GB GPUs
# (64K active context by default, up to 262144 native context via override).
DSH_DEFAULTS: dict[str, str] = {
    "KOOKAI_DSH_CONTEXT_WINDOW": "65536",
    "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "8192",
    "KOOKAI_DSH_TIMEOUT_MS": "1800000",
    "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS": "1800000",
    "KOOKAI_DSH_RETRY_MAX_RETRIES": "1",
    "KOOKAI_DSH_THINKING_FORMAT": "chat-template",
    "KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY": "enable_thinking",
    "KOOKAI_DSH_MAX_REQUEST_IMAGES": "8",
    "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES": "10485760",
    "KOOKAI_DSH_LITE_HARNESS": "1",
    "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.75",
    "KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS": "6144",
    "KOOKAI_DSH_COMPACTION_RETAIN_RATIO": "0.25",
    "KOOKAI_DSH_COMPACTION_MAX_TOKENS": "2048",
    "KOOKAI_DSH_COMPACTION_MAX_RETRIES": "2",
    "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS": "12288",
    "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS": "6144",
    "KOOKAI_DSH_TOOL_PRUNE_TAIL_CHARS": "2048",
    "KOOKAI_DSH_SPILL_MAX_INLINE_TOKENS": "4096",
}


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, "") or "").strip() or default


def enabled() -> bool:
    return _env(ENV_ENABLED).lower() in TRUTHY_VALUES


def use_harness() -> bool:
    """Return True when OCC-4B should route through the local tool harness (default: True)."""
    return _env(ENV_HARNESS, "dsh").lower() not in FALSY_VALUES


def vision_enabled() -> bool:
    """Return True when OCC-4B vision (`mmproj-OCC-4B-F16.gguf`) is advertised (default: True)."""
    return _env(ENV_VISION, "1").lower() not in FALSY_VALUES


def thinking_enabled() -> bool:
    """Return True when OCC-4B per-turn thinking toggle is advertised (default: True)."""
    return _env(ENV_THINKING, "1").lower() not in FALSY_VALUES


def base_url() -> str:
    """Return the normalized OCC-4B endpoint URL (raises ValueError if invalid)."""
    return normalize_base_url(_env(ENV_URL, DEFAULT_URL))


def api_key() -> str:
    return _env(ENV_API_KEY)


def _dsh_override_key(generic_key: str) -> str:
    return ENV_DSH_OVERRIDE_PREFIX + generic_key.removeprefix("KOOKAI_DSH_")


def dsh_env(base: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build the DeepSeek Harness settings env for the OCC-4B endpoint.

    OCC-4B defaults override ambient `KOOKAI_DSH_*` values (which may be tuned
    for another local endpoint). Explicit `KOOKAI_OCC4B_DSH_*` keys win over the
    defaults.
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
    capabilities.update(
        {
            "effort": [],
            "speed": [],
            "thinking": thinking_enabled(),
            "thinking_required": False,
            "vision": vision_enabled(),
        }
    )
    item["capabilities"] = capabilities
    return item


def discover_models(force: bool = False, wait_seconds: float = 0.0) -> list[dict]:
    """Return local catalog entries advertised by the OCC-4B endpoint."""
    del wait_seconds  # local HTTP: discovery is immediate
    if not enabled():
        return []
    try:
        url = base_url()
    except ValueError as exc:
        logging.warning("OCC-4B endpoint URL is invalid: %s", exc)
        return []
    try:
        models = discover_local_models(
            force=force,
            base_url=url,
            api_key=api_key(),
            endpoint=LOCAL_ENDPOINT_ID,
        )
    except Exception as exc:  # discovery must never break the catalog
        logging.warning("OCC-4B model discovery failed: %s", exc)
        return []
    return [
        _normalise_entry(model)
        for model in (models or ())
        if isinstance(model, dict)
    ]


def notify_env_changed() -> None:
    """Forget cached discovery after a local `.env` reload."""
    try:
        clear_discovery_cache()
    except Exception:
        pass
