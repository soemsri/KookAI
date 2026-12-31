"""Automated model discovery and catalog synchronization for all KookAI providers."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

try:
    import tomllib
except ImportError:  # Python 3.10 can still use seeds and the other providers.
    tomllib = None

from model_catalog import (
    ModelCatalogError,
    load_model_catalog,
    save_model_catalog,
    validate_model_catalog,
)
from cli_manager import resolve_cli_executable

LOGGER = logging.getLogger(__name__)

_sync_lock = threading.Lock()
_last_auto_sync_time: float = 0.0

DISCOVERY_TIMEOUT_SECONDS = 6
PUBLIC_MODEL_REGISTRY_URL = "https://models.dev/api.json"


def _validated_candidate(candidate: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Do not let one malformed upstream entry invalidate the whole catalog."""
    try:
        validate_model_catalog({
            "schema_version": 1, "catalog_version": "discovery",
            "default_model": candidate["id"], "models": [candidate],
        })
        return candidate
    except (ModelCatalogError, KeyError, TypeError, ValueError):
        return None


def parse_public_registry_models(payload: Any) -> list[dict[str, Any]]:
    """Import coding-capable public models, not account availability or credentials.

    Codex and AGY use their CLI catalogs. Kimi requires *configured aliases*,
    so public API model IDs must not be passed to its --model option.
    """
    if not isinstance(payload, dict):
        return []
    routes = {
        "anthropic": ("claude", "Claude", "claude", "claude-", {"low", "medium", "high", "xhigh", "max"}),
        "meta": ("muse", "Muse", "muse", "muse-", {"low", "medium", "high"}),
        "deepseek": ("deepseek", "DeepSeek", "deepseek", "deepseek-", set()),
        "xai": ("xai", "Grok", "xai", "grok-", {"low", "medium", "high"}),
        "zai-coding-plan": ("zai", "GLM", "zai", "glm-", set()),
    }
    result = []
    for source, (provider, badge, bucket, prefix, supported_efforts) in routes.items():
        block = payload.get(source)
        entries = block.get("models") if isinstance(block, dict) else None
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            slug = entry.get("id", key)
            modalities = entry.get("modalities")
            if (not isinstance(slug, str) or not slug.startswith(prefix)
                    or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", slug)
                    or entry.get("status") in ("deprecated", "alpha", "retired")
                    or entry.get("type") not in (None, "text", "chat", "language")
                    or entry.get("tool_call") is not True
                    or not isinstance(modalities, dict)
                    or not isinstance(modalities.get("output"), list)
                    or "text" not in modalities["output"]):
                continue
            label = entry.get("name") or slug
            if not isinstance(label, str):
                continue
            effort = []
            options = entry.get("reasoning_options")
            for option in options if isinstance(options, list) else []:
                if not isinstance(option, dict) or option.get("type") != "effort":
                    continue
                values = option.get("values")
                for value in values if isinstance(values, list) else []:
                    if isinstance(value, str) and value in supported_efforts:
                        mapped = "Extra" if value == "xhigh" else value.title()
                        if mapped and mapped not in effort:
                            effort.append(mapped)
            # Only expose controls actually accepted by this project's adapters.
            thinking = entry.get("reasoning") is True and provider in {"claude", "xai", "muse"}
            candidate = _validated_candidate({
                "id": label, "label": label,
                "description": f"{badge} model from the public models.dev registry",
                "provider": provider,
                "cli_model": f"zai-coding-plan/{slug}" if provider == "zai" else slug,
                "badge": badge, "usage_bucket": bucket, "enabled": True,
                "capabilities": {"effort": effort, "speed": [], "thinking": thinking,
                                 "thinking_required": thinking and provider in {"xai", "muse"}},
            })
            if candidate:
                result.append(candidate)
    return result


def discover_public_registry_models() -> list[dict[str, Any]]:
    """Fetch a bounded public catalog without transmitting user credentials."""
    try:
        request = urllib.request.Request(PUBLIC_MODEL_REGISTRY_URL, headers={
            "User-Agent": "KookAI/1.0 (model-discovery)", "Accept": "application/json",
        })
        with urllib.request.urlopen(request, timeout=DISCOVERY_TIMEOUT_SECONDS) as response:
            data = response.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Public model registry exceeds size limit")
        return parse_public_registry_models(json.loads(data))
    except Exception as exc:
        LOGGER.debug("Public model registry unavailable (%s); retaining cached models", type(exc).__name__)
        return []


def discover_codex_live_models() -> list[dict[str, Any]]:
    """Use the existing read-only app-server transport; never start an AI turn."""
    from codex_backend import _codex_app_server_exchange, _codex_initialize_message

    models = []
    cursor = None
    seen_cursors = set()
    deadline = time.monotonic() + DISCOVERY_TIMEOUT_SECONDS
    try:
        while time.monotonic() < deadline:
            params = {"limit": 100, "includeHidden": False}
            if cursor:
                params["cursor"] = cursor
            replies = _codex_app_server_exchange([
                _codex_initialize_message(),
                {"jsonrpc": "2.0", "method": "initialized", "params": {}},
                {"jsonrpc": "2.0", "id": "models", "method": "model/list", "params": params},
            ], {"models"}, timeout_seconds=max(0.01, deadline - time.monotonic()))
            result = replies.get("models", {}).get("result", {})
            entries = result.get("data", []) if isinstance(result, dict) else []
            for entry in entries if isinstance(entries, list) else []:
                if not isinstance(entry, dict) or entry.get("hidden") is True:
                    continue
                efforts = entry.get("supportedReasoningEfforts")
                parsed = parse_codex_cache_entry({
                    "slug": entry.get("model"), "display_name": entry.get("displayName") or "",
                    "description": entry.get("description") or "Codex model from the installed CLI",
                    "supported_reasoning_levels": [
                        {"effort": value.get("reasoningEffort")}
                        for value in (efforts if isinstance(efforts, list) else []) if isinstance(value, dict)
                    ],
                })
                if parsed and _validated_candidate(parsed):
                    # Missing effort metadata must not invent model capabilities.
                    if not efforts:
                        parsed["capabilities"]["effort"] = []
                    models.append(parsed)
            cursor = result.get("nextCursor") if isinstance(result, dict) else None
            if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
    except Exception as exc:
        LOGGER.debug("Codex live model listing unavailable (%s); using cache", type(exc).__name__)
    return models

# ---------------------------------------------------------------------------
# Seed registries for all supported providers
# ---------------------------------------------------------------------------

KNOWN_CODEX_MODELS: list[dict[str, Any]] = [
    {
        "id": "6.1 Sol",
        "label": "6.1 Sol",
        "description": "Latest workhorse model for coding and everyday work",
        "provider": "codex",
        "cli_model": "gpt-6.1-sol",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High", "Ultra"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "6 Astra",
        "label": "6 Astra",
        "description": "Our most capable model for complex, demanding work",
        "provider": "codex",
        "cli_model": "gpt-6-astra",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High", "Ultra"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "6 Sol",
        "label": "6 Sol",
        "description": "Codex GPT-6 Sol for complex, open-ended work",
        "provider": "codex",
        "cli_model": "gpt-6-sol",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High", "Ultra"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "6 Luna",
        "label": "6 Luna",
        "description": "Codex GPT-6 Luna for clear, repeatable work",
        "provider": "codex",
        "cli_model": "gpt-6-luna",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "6 Terra",
        "label": "6 Terra",
        "description": "Codex GPT-6 Terra everyday all-rounder",
        "provider": "codex",
        "cli_model": "gpt-6-terra",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High", "Ultra"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "5.6 Sol",
        "label": "5.6 Sol",
        "description": "Codex for complex, open-ended work",
        "provider": "codex",
        "cli_model": "gpt-5.6-sol",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High", "Ultra"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "5.6 Terra",
        "label": "5.6 Terra",
        "description": "Codex everyday all-rounder",
        "provider": "codex",
        "cli_model": "gpt-5.6-terra",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High", "Ultra"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "5.6 Luna",
        "label": "5.6 Luna",
        "description": "Codex for clear, repeatable work",
        "provider": "codex",
        "cli_model": "gpt-5.6-luna",
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": ["Light", "Medium", "High", "Extra High"],
            "speed": ["Standard", "Fast"],
            "thinking": False,
            "thinking_required": False,
        },
    },
]

KNOWN_AGY_MODELS: list[dict[str, Any]] = [
    {
        "id": "Gemini 4 Carbon (High)",
        "label": "Gemini 4 Carbon (High)",
        "description": "Google flagship frontier reasoning model",
        "provider": "agy",
        "cli_model": "gemini-4-carbon-high",
        "badge": "Carbon",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Carbon (Medium)",
        "label": "Gemini 4 Carbon (Medium)",
        "description": "Balanced frontier reasoning model",
        "provider": "agy",
        "cli_model": "gemini-4-carbon-medium",
        "badge": "Carbon",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Carbon (Low)",
        "label": "Gemini 4 Carbon (Low)",
        "description": "Fast frontier reasoning model",
        "provider": "agy",
        "cli_model": "gemini-4-carbon-low",
        "badge": "Carbon",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Argon (High)",
        "label": "Gemini 4 Argon (High)",
        "description": "Google flagship frontier reasoning model",
        "provider": "agy",
        "cli_model": "gemini-4-argon-high",
        "badge": "Argon",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Argon (Medium)",
        "label": "Gemini 4 Argon (Medium)",
        "description": "Balanced frontier reasoning model",
        "provider": "agy",
        "cli_model": "gemini-4-argon-medium",
        "badge": "Argon",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Argon (Low)",
        "label": "Gemini 4 Argon (Low)",
        "description": "Fast frontier reasoning model",
        "provider": "agy",
        "cli_model": "gemini-4-argon-low",
        "badge": "Argon",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Hydrogen (XHigh)",
        "label": "Gemini 4 Hydrogen (XHigh)",
        "description": "Google experimental frontier model with maximum reasoning effort",
        "provider": "agy",
        "cli_model": "gemini-4-hydrogen-xhigh",
        "badge": "Hydrogen",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Hydrogen (High)",
        "label": "Gemini 4 Hydrogen (High)",
        "description": "Google experimental frontier model with high reasoning effort",
        "provider": "agy",
        "cli_model": "gemini-4-hydrogen-high",
        "badge": "Hydrogen",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Hydrogen (Medium)",
        "label": "Gemini 4 Hydrogen (Medium)",
        "description": "Google experimental frontier model with balanced reasoning effort",
        "provider": "agy",
        "cli_model": "gemini-4-hydrogen-medium",
        "badge": "Hydrogen",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 4 Hydrogen (Low)",
        "label": "Gemini 4 Hydrogen (Low)",
        "description": "Google experimental frontier model with fast reasoning effort",
        "provider": "agy",
        "cli_model": "gemini-4-hydrogen-low",
        "badge": "Hydrogen",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 3.8 Flash (High)",
        "label": "Gemini 3.8 Flash (High)",
        "description": "Fastest response, ideal for coding tasks",
        "provider": "agy",
        "cli_model": "gemini-3.8-flash-high",
        "badge": "Flash",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 3.8 Flash (Medium)",
        "label": "Gemini 3.8 Flash (Medium)",
        "description": "Balanced speed and performance",
        "provider": "agy",
        "cli_model": "gemini-3.8-flash-medium",
        "badge": "Flash",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 3.8 Flash (Low)",
        "label": "Gemini 3.8 Flash (Low)",
        "description": "Fast, low resource usage",
        "provider": "agy",
        "cli_model": "gemini-3.8-flash-low",
        "badge": "Flash",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 3.7 Flash (High)",
        "label": "Gemini 3.7 Flash (High)",
        "description": "Fastest response, ideal for coding tasks",
        "provider": "agy",
        "cli_model": "gemini-3.7-flash-high",
        "badge": "Flash",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
    {
        "id": "Gemini 3.1 Pro (High)",
        "label": "Gemini 3.1 Pro (High)",
        "description": "High intelligence, ideal for complex problem solving",
        "provider": "agy",
        "cli_model": "gemini-3.1-pro-high",
        "badge": "Pro",
        "usage_bucket": "gemini",
        "enabled": True,
        "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
    },
]

KNOWN_CLAUDE_MODELS: list[dict[str, Any]] = [
    {
        "id": "Mythos 5.1",
        "label": "Mythos 5.1",
        "description": "Anthropic Mythos 5.1 next-generation frontier intelligence model",
        "provider": "claude",
        "cli_model": "claude-mythos-5-1",
        "badge": "Mythos",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Mythos 5",
        "label": "Mythos 5",
        "description": "Anthropic Mythos 5 frontier reasoning and architecture model",
        "provider": "claude",
        "cli_model": "claude-mythos-5",
        "badge": "Mythos",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Claude Mythos 5.1 (High)",
        "label": "Claude Mythos 5.1 (High)",
        "description": "Anthropic Claude Mythos 5.1 (High) model",
        "provider": "claude",
        "cli_model": "claude-mythos-5-1-high",
        "badge": "Mythos",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Claude Mythos 5.1 (Medium)",
        "label": "Claude Mythos 5.1 (Medium)",
        "description": "Anthropic Claude Mythos 5.1 (Medium) model",
        "provider": "claude",
        "cli_model": "claude-mythos-5-1-medium",
        "badge": "Mythos",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Claude Mythos 5.1 (Low)",
        "label": "Claude Mythos 5.1 (Low)",
        "description": "Anthropic Claude Mythos 5.1 (Low) model",
        "provider": "claude",
        "cli_model": "claude-mythos-5-1-low",
        "badge": "Mythos",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Fable 5.2",
        "label": "Fable 5.2",
        "description": "Anthropic Fable 5.2 next-generation agent model",
        "provider": "claude",
        "cli_model": "claude-fable-5-2",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Fable 5.1",
        "label": "Fable 5.1",
        "description": "Anthropic Fable 5.1 next-generation agent model",
        "provider": "claude",
        "cli_model": "claude-fable-5-1",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Fable 5",
        "label": "Fable 5",
        "description": "Anthropic Fable 5 next-generation agent model",
        "provider": "claude",
        "cli_model": "fable",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Opus 5.5",
        "label": "Opus 5.5",
        "description": "For complex work and everyday tasks",
        "provider": "claude",
        "cli_model": "claude-opus-5-5",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Claude Opus 5.5 (High)",
        "label": "Claude Opus 5.5 (High)",
        "description": "Anthropic Claude Opus 5.5 (High) model",
        "provider": "claude",
        "cli_model": "claude-opus-5-5-high",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Claude Opus 5.5 (Medium)",
        "label": "Claude Opus 5.5 (Medium)",
        "description": "Anthropic Claude Opus 5.5 (Medium) model",
        "provider": "claude",
        "cli_model": "claude-opus-5-5-medium",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Claude Opus 5.5 (Low)",
        "label": "Claude Opus 5.5 (Low)",
        "description": "Anthropic Claude Opus 5.5 (Low) model",
        "provider": "claude",
        "cli_model": "claude-opus-5-5-low",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Opus 5",
        "label": "Opus 5",
        "description": "Anthropic Opus 5 premier reasoning and architectural model",
        "provider": "claude",
        "cli_model": "opus",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Sonnet 5.5",
        "label": "Sonnet 5.5",
        "description": "Anthropic Sonnet 5.5 balanced performance and speed",
        "provider": "claude",
        "cli_model": "claude-sonnet-5-5",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Claude Sonnet 5.5 (High)",
        "label": "Claude Sonnet 5.5 (High)",
        "description": "Anthropic Claude Sonnet 5.5 (High) model",
        "provider": "claude",
        "cli_model": "claude-sonnet-5-5-high",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Claude Sonnet 5.5 (Medium)",
        "label": "Claude Sonnet 5.5 (Medium)",
        "description": "Anthropic Claude Sonnet 5.5 (Medium) model",
        "provider": "claude",
        "cli_model": "claude-sonnet-5-5-medium",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Claude Sonnet 5.5 (Low)",
        "label": "Claude Sonnet 5.5 (Low)",
        "description": "Anthropic Claude Sonnet 5.5 (Low) model",
        "provider": "claude",
        "cli_model": "claude-sonnet-5-5-low",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Sonnet 5",
        "label": "Sonnet 5",
        "description": "Anthropic Sonnet 5 balanced performance and speed",
        "provider": "claude",
        "cli_model": "sonnet",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Haiku 5.5",
        "label": "Haiku 5.5",
        "description": "Anthropic Haiku 5.5 fast reasoning and execution",
        "provider": "claude",
        "cli_model": "claude-haiku-5-5",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": False,
        },
    },
    {
        "id": "Haiku 4.5",
        "label": "Haiku 4.5",
        "description": "Anthropic Haiku 4.5 lightning fast execution",
        "provider": "claude",
        "cli_model": "haiku",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": False,
            "thinking_required": False,
        },
    },
    {
        "id": "Opus 4.8",
        "label": "Opus 4.8",
        "description": "Anthropic Opus 4.8 high-tier reasoning",
        "provider": "claude",
        "cli_model": "claude-opus-4-8",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Opus 4.7",
        "label": "Opus 4.7",
        "description": "Anthropic Opus 4.7 advanced coding intelligence",
        "provider": "claude",
        "cli_model": "claude-opus-4-7",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Extra", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Sonnet 4.6",
        "label": "Sonnet 4.6",
        "description": "Anthropic Sonnet 4.6 high efficiency agent",
        "provider": "claude",
        "cli_model": "claude-sonnet-4-6",
        "badge": "Claude",
        "usage_bucket": "claude",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High", "Max"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
]

KNOWN_GROK_MODELS: list[dict[str, Any]] = [
    {
        "id": "Grok 4.6",
        "label": "Grok 4.6",
        "description": "xAI Grok 4.6 frontier agent model",
        "provider": "xai",
        "cli_model": "grok-4.6",
        "badge": "Grok",
        "usage_bucket": "xai",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Grok 4.5",
        "label": "Grok 4.5",
        "description": "xAI Grok 4.5 high capability model",
        "provider": "xai",
        "cli_model": "grok-4.5",
        "badge": "Grok",
        "usage_bucket": "xai",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Grok 4.20 Reasoning",
        "label": "Grok 4.20 Reasoning",
        "description": "xAI Grok 4.20 deep reasoning model",
        "provider": "xai",
        "cli_model": "grok-4.20",
        "badge": "Grok",
        "usage_bucket": "xai",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Grok Build 0.1",
        "label": "Grok Build 0.1",
        "description": "xAI Grok developer build preview",
        "provider": "xai",
        "cli_model": "grok-build-0.1",
        "badge": "Grok",
        "usage_bucket": "xai",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
]

KNOWN_KIMI_MODELS: list[dict[str, Any]] = [
    {
        "id": "Kimi K3",
        "label": "Kimi K3",
        "description": "Moonshot Kimi K3 reasoning model for long-context coding",
        "provider": "kimi",
        "cli_model": "kimi-for-coding/k3",
        "badge": "Kimi",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Kimi K2.5",
        "label": "Kimi K2.5",
        "description": "Moonshot Kimi K2.5 fast coding model",
        "provider": "kimi",
        "cli_model": "kimi-for-coding/k2.5",
        "badge": "Kimi",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
]

KNOWN_MUSE_MODELS: list[dict[str, Any]] = [
    {
        "id": "Muse Spark 1.2",
        "label": "Muse Spark 1.2",
        "description": "Meta Muse Spark 1.2 interactive coding agent",
        "provider": "muse",
        "cli_model": "muse-spark-1.2",
        "badge": "Muse",
        "usage_bucket": "muse",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "Muse Spark 1.3",
        "label": "Muse Spark 1.3",
        "description": "Meta Muse Spark 1.3 enhanced speed and precision",
        "provider": "muse",
        "cli_model": "muse-spark-1.3",
        "badge": "Muse",
        "usage_bucket": "muse",
        "enabled": True,
        "capabilities": {
            "effort": ["Low", "Medium", "High"],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
]

KNOWN_DEEPSEEK_MODELS: list[dict[str, Any]] = [
    {
        "id": "DeepSeek Pro 0813",
        "label": "DeepSeek Pro 0813",
        "description": "DeepSeek Pro flagship coding model",
        "provider": "deepseek",
        "cli_model": "deepseek-pro-0813",
        "badge": "DeepSeek",
        "usage_bucket": "deepseek",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "DeepSeek V4",
        "label": "DeepSeek V4",
        "description": "DeepSeek V4 next-generation model",
        "provider": "deepseek",
        "cli_model": "deepseek-v4",
        "badge": "DeepSeek",
        "usage_bucket": "deepseek",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "DeepSeek R1",
        "label": "DeepSeek R1",
        "description": "DeepSeek R1 reasoning architecture",
        "provider": "deepseek",
        "cli_model": "deepseek-reasoner",
        "badge": "DeepSeek",
        "usage_bucket": "deepseek",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "DeepSeek V3",
        "label": "DeepSeek V3",
        "description": "DeepSeek V3 multi-turn conversational agent",
        "provider": "deepseek",
        "cli_model": "deepseek-chat",
        "badge": "DeepSeek",
        "usage_bucket": "deepseek",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
]

KNOWN_ZAI_MODELS: list[dict[str, Any]] = [
    {
        "id": "GLM 5.2",
        "label": "GLM 5.2",
        "description": "Z.ai GLM 5.2 coding and reasoning agent",
        "provider": "zai",
        "cli_model": "zai-coding-plan/glm-5.2",
        "badge": "GLM",
        "usage_bucket": "zai",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "GLM 5 Turbo",
        "label": "GLM 5 Turbo",
        "description": "Z.ai GLM 5 Turbo high-speed model",
        "provider": "zai",
        "cli_model": "zai-coding-plan/glm-5-turbo",
        "badge": "GLM",
        "usage_bucket": "zai",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "GLM 4.7",
        "label": "GLM 4.7",
        "description": "Z.ai GLM 4.7 balanced code generation",
        "provider": "zai",
        "cli_model": "zai-coding-plan/glm-4.7",
        "badge": "GLM",
        "usage_bucket": "zai",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
    {
        "id": "GLM 4.5 Air",
        "label": "GLM 4.5 Air",
        "description": "Z.ai GLM 4.5 Air lightweight agent",
        "provider": "zai",
        "cli_model": "zai-coding-plan/glm-4.5-air",
        "badge": "GLM",
        "usage_bucket": "zai",
        "enabled": True,
        "capabilities": {
            "effort": [],
            "speed": [],
            "thinking": True,
            "thinking_required": True,
        },
    },
]

# ---------------------------------------------------------------------------
# Codex Parser & Discovery
# ---------------------------------------------------------------------------

_CODEX_BASE_EFFORTS = ["Light", "Medium", "High", "Extra High"]


def normalize_codex_label(slug: str, display_name: Optional[str] = None) -> str:
    """Format a clean, concise model ID/label from a Codex slug or display name."""
    raw = (display_name or "").strip()
    if raw.lower().startswith("gpt-"):
        cleaned = raw[4:].strip()
    elif raw.lower().startswith("gpt "):
        cleaned = raw[4:].strip()
    else:
        cleaned = raw

    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        s = slug.strip()
        if s.lower().startswith("gpt-"):
            s = s[4:]
        cleaned = s.replace("-", " ").title()

    return cleaned


def parse_codex_cache_entry(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Convert an entry from ~/.codex/models_cache.json into a KookAI model catalog item."""
    from codex_backend import CODEX_EFFORT_LABELS

    if not isinstance(entry, dict):
        return None

    visibility = str(entry.get("visibility", "")).lower()
    if visibility == "hide":
        return None

    slug = str(entry.get("slug", "")).strip()
    if not slug or not slug.startswith("gpt-"):
        return None

    display_name = str(entry.get("display_name", "")).strip()
    label = normalize_codex_label(slug, display_name)
    if not label:
        return None

    effort_levels = []
    for r in entry.get("supported_reasoning_levels", []):
        if isinstance(r, dict):
            eff = str(r.get("effort", "")).lower()
            mapped = CODEX_EFFORT_LABELS.get(eff)
            if mapped and mapped not in effort_levels:
                effort_levels.append(mapped)

    if not effort_levels:
        effort_levels = _CODEX_BASE_EFFORTS.copy()

    speed_tiers = ["Standard"]
    additional_tiers = [str(t).lower() for t in entry.get("additional_speed_tiers", [])]
    service_tiers = [
        str(t.get("id", "")).lower()
        for t in entry.get("service_tiers", [])
        if isinstance(t, dict)
    ]
    if "fast" in additional_tiers or "priority" in service_tiers or "fast" in service_tiers:
        speed_tiers.append("Fast")

    description = str(entry.get("description", "")).strip()
    if not description:
        description = f"Codex GPT {label}"

    return {
        "id": label,
        "label": label,
        "description": description[:240],
        "provider": "codex",
        "cli_model": slug,
        "badge": "Codex",
        "usage_bucket": "gpt",
        "enabled": True,
        "capabilities": {
            "effort": effort_levels,
            "speed": speed_tiers,
            "thinking": False,
            "thinking_required": False,
        },
    }


def discover_codex_models(cache_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover Codex models from local cache (~/.codex/models_cache.json) and seed registry."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_CODEX_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    target_path = cache_path or os.path.join(
        os.path.expanduser(os.environ.get("CODEX_HOME", "~/.codex")), "models_cache.json"
    )
    if os.path.isfile(target_path):
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                models = data.get("models", [])
                for entry in models:
                    item = parse_codex_cache_entry(entry)
                    if item:
                        discovered[item["cli_model"]] = item
        except Exception as exc:
            LOGGER.debug("Could not read Codex models_cache.json: %s", exc)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# AGY / Gemini Parser & Discovery
# ---------------------------------------------------------------------------

def parse_agy_models_output(output: str) -> list[dict[str, Any]]:
    """Parse output from `agy models` CLI command into model catalog items."""
    results: list[dict[str, Any]] = []
    if not output:
        return results

    for line in output.splitlines():
        line = line.strip()
        if not line or "Fetching available models" in line:
            continue

        slug = ""
        name = ""
        if "\t" in line:
            parts = line.split("\t", 1)
            slug = parts[0].strip()
            name = parts[1].strip()
        else:
            match = re.match(r"^([a-zA-Z0-9\.\-_]+)\s{2,}(.+)$", line)
            if match:
                slug = match.group(1).strip()
                name = match.group(2).strip()

        if not slug or not name:
            continue

        slug_lower = slug.lower()
        name_lower = name.lower()

        # Route usage bucket
        if "gemini" in slug_lower or "gemini" in name_lower:
            usage_bucket = "gemini"
        elif "claude" in slug_lower or "claude" in name_lower:
            usage_bucket = "claude"
        elif "gpt" in slug_lower or "oss" in slug_lower:
            usage_bucket = "gpt"
        else:
            usage_bucket = "gemini"

        # Badge
        if "carbon" in name_lower or "carbon" in slug_lower:
            badge = "Carbon"
        elif "flash" in name_lower:
            badge = "Flash"
        elif "pro" in name_lower:
            badge = "Pro"
        elif "argon" in name_lower:
            badge = "Argon"
        elif "hydrogen" in name_lower or "hydrogen" in slug_lower:
            badge = "Hydrogen"
        elif "mythos" in name_lower or "mythos" in slug_lower:
            badge = "Mythos"
        elif "claude" in name_lower or "claude" in slug_lower:
            badge = "Claude"
        elif "gpt" in name_lower or "gpt" in slug_lower or "oss" in slug_lower:
            badge = "GPT"
        elif "thinking" in name_lower:
            badge = "Thinking"
        else:
            badge = "Gemini"

        is_claude_cli_model = slug_lower.startswith(("claude-opus-5-5", "claude-sonnet-5-5", "claude-mythos", "claude-fable"))
        provider = "claude" if is_claude_cli_model else "agy"
        description = f"Anthropic {name} model" if is_claude_cli_model else f"Antigravity {name} model"
        capabilities = (
            {
                "effort": ["Low", "Medium", "High", "Extra", "Max"],
                "speed": [],
                "thinking": True,
                "thinking_required": False,
            }
            if is_claude_cli_model
            else {
                "effort": [],
                "speed": [],
                "thinking": False,
                "thinking_required": False,
            }
        )

        results.append({
            "id": name,
            "label": name,
            "description": description,
            "provider": provider,
            "cli_model": slug,
            "badge": badge,
            "usage_bucket": usage_bucket,
            "enabled": True,
            "capabilities": capabilities,
        })

    return results


def discover_agy_models(cli_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover AGY / Gemini models via `agy models` CLI command and seed registry."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_AGY_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    resolved_path = cli_path or resolve_cli_executable("agy") or shutil.which("agy")
    if resolved_path and os.path.isfile(resolved_path) and os.access(resolved_path, os.X_OK):
        try:
            cmd = [resolved_path, "models"]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed = parse_agy_models_output(proc.stdout)
                for item in parsed:
                    discovered[item["cli_model"]] = item
        except Exception as exc:
            LOGGER.debug("Could not run agy models: %s", exc)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Claude Discovery
# ---------------------------------------------------------------------------

def discover_claude_models(cli_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover Claude Code models via seed registry and environment."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_CLAUDE_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Grok / xAI Discovery
# ---------------------------------------------------------------------------

def parse_grok_models_output(output: str) -> list[dict[str, Any]]:
    """Parse models from `grok models` CLI command output."""
    results: list[dict[str, Any]] = []
    if not output:
        return results

    seen_slugs = set()
    for line in output.splitlines():
        match = re.search(r"\b(grok-[a-zA-Z0-9\.\-_]+)\b", line)
        if not match:
            continue
        slug = match.group(1).strip()
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)

        # Normalize label: e.g. grok-4.5 -> Grok 4.5, grok-4.20 -> Grok 4.20
        clean_part = slug[5:].replace("-", " ").strip()
        label = f"Grok {clean_part.title()}"

        results.append({
            "id": label,
            "label": label,
            "description": f"xAI {label} agent model",
            "provider": "xai",
            "cli_model": slug,
            "badge": "Grok",
            "usage_bucket": "xai",
            "enabled": True,
            "capabilities": {
                "effort": ["Low", "Medium", "High"],
                "speed": [],
                "thinking": True,
                "thinking_required": True,
            },
        })

    return results


def discover_grok_models(cli_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover xAI Grok models via `grok models` CLI command and seed registry."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_GROK_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    resolved_path = cli_path or resolve_cli_executable("grok") or shutil.which("grok")
    if resolved_path and os.path.isfile(resolved_path) and os.access(resolved_path, os.X_OK):
        try:
            cmd = [resolved_path, "models"]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed = parse_grok_models_output(proc.stdout)
                for item in parsed:
                    discovered[item["cli_model"]] = item
        except Exception as exc:
            LOGGER.debug("Could not run grok models: %s", exc)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Kimi Discovery
# ---------------------------------------------------------------------------

def discover_kimi_models(config_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover Moonshot Kimi Code models from local configuration and seeds."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_KIMI_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    target = config_path or os.path.join(
        os.path.expanduser(os.environ.get("KIMI_CODE_HOME", "~/.kimi-code")), "config.toml"
    )
    if tomllib is not None and os.path.isfile(target):
        try:
            with open(target, "rb") as handle:
                config = tomllib.load(handle)
            # Never copy provider credentials, endpoints, or arbitrary config into the catalog.
            entries = config.get("models", {})
            for alias, entry in entries.items() if isinstance(entries, dict) else []:
                if not isinstance(entry, dict) or not isinstance(alias, str) or alias.startswith("-"):
                    continue
                slug = entry.get("model")
                provider = entry.get("provider", "")
                if not isinstance(slug, str) or not isinstance(provider, str):
                    continue
                if not ("kimi" in provider.lower() or slug.startswith(("kimi-", "k2", "k3"))):
                    continue
                candidate = _validated_candidate({
                    "id": f"Kimi {alias}", "label": f"Kimi {alias}",
                    "description": "Configured Kimi Code model alias",
                    "provider": "kimi", "cli_model": alias, "badge": "Kimi",
                    "usage_bucket": "gpt", "enabled": True,
                    "capabilities": {"effort": [], "speed": [], "thinking": False, "thinking_required": False},
                })
                if candidate:
                    discovered[alias] = candidate
        except Exception as exc:
            LOGGER.debug("Kimi model aliases unavailable (%s)", type(exc).__name__)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Muse Discovery
# ---------------------------------------------------------------------------

def discover_muse_models(cli_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover Meta Muse models from CLI environment and seeds."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_MUSE_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# DeepSeek Discovery
# ---------------------------------------------------------------------------

def discover_deepseek_models() -> list[dict[str, Any]]:
    """Discover DeepSeek models from environment and seeds."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_DEEPSEEK_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Z.ai GLM Discovery
# ---------------------------------------------------------------------------

def discover_zai_models(cli_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Discover Z.ai GLM models from OpenCode CLI environment and seeds."""
    discovered: dict[str, dict[str, Any]] = {}

    for model in KNOWN_ZAI_MODELS:
        discovered[model["cli_model"]] = copy.deepcopy(model)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# Aggregator & Synchronizer
# ---------------------------------------------------------------------------

def discover_all_models() -> list[dict[str, Any]]:
    """Discover models across all supported KookAI providers."""
    candidates: list[dict[str, Any]] = []

    discovery_handlers = [
        ("Codex", discover_codex_models),
        ("AGY", discover_agy_models),
        ("Claude", discover_claude_models),
        ("Grok", discover_grok_models),
        ("Kimi", discover_kimi_models),
        ("Muse", discover_muse_models),
        ("DeepSeek", discover_deepseek_models),
        ("Z.ai", discover_zai_models),
        ("Codex live", discover_codex_live_models),
        ("Public registry", discover_public_registry_models),
    ]

    # Keep provider/result ordering stable while independent bounded I/O runs in parallel.
    with ThreadPoolExecutor(max_workers=len(discovery_handlers), thread_name_prefix="model-discovery") as pool:
        pending = [(name, pool.submit(handler)) for name, handler in discovery_handlers]
        for name, future in pending:
            try:
                candidates.extend(future.result())
            except Exception as exc:
                LOGGER.debug("Error discovering %s models (%s)", name, type(exc).__name__)

    return candidates


def configure_all_backends(models: list[dict[str, Any]]) -> None:
    """Refresh runtime model mappings across all provider backends."""
    try:
        import codex_backend
        codex_backend.configure_codex_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring codex catalog: %s", exc)

    try:
        import claude_backend
        claude_backend.configure_claude_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring claude catalog: %s", exc)

    try:
        import kimi_backend
        kimi_backend.configure_kimi_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring kimi catalog: %s", exc)

    try:
        import grok_backend
        grok_backend.configure_grok_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring grok catalog: %s", exc)

    try:
        import muse_backend
        muse_backend.configure_muse_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring muse catalog: %s", exc)

    try:
        import deepseek_backend
        deepseek_backend.configure_deepseek_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring deepseek catalog: %s", exc)

    try:
        import zai_backend
        zai_backend.configure_zai_catalog(models)
    except Exception as exc:
        LOGGER.debug("Error configuring zai catalog: %s", exc)


def _refresh_astra_efforts(models: list[dict], candidates: list[dict]) -> bool:
    """Repair the stock 6.3 Astra list without replacing user-managed catalog entries."""
    def is_astra(model: dict) -> bool:
        return model["provider"] == "codex" and model["cli_model"] == "gpt-6.3-astra"

    astra = next((m for m in models if is_astra(m)), None)
    if not astra or not astra["enabled"]:
        return False

    # Live model/list follows cache discovery. Neither an empty response nor
    # the cache parser's default list is evidence for downgrading a saved list.
    levels = next((
        m["capabilities"]["effort"] for m in reversed(candidates)
        if is_astra(m) and m["capabilities"]["effort"] not in ([], _CODEX_BASE_EFFORTS)
    ), None)
    current = astra["capabilities"]["effort"]
    if not levels or levels == current:
        return False
    # Old discovery collapsed Max into Ultra and dropped Persistent.
    legacy = [e for e in current if e not in {"Max", "Persistent"}]
    if legacy not in (_CODEX_BASE_EFFORTS, _CODEX_BASE_EFFORTS + ["Ultra"]):
        return False
    astra["capabilities"]["effort"] = levels.copy()
    return True


def sync_model_catalog(
    catalog_path: str,
    *,
    force: bool = False,
) -> tuple[dict[str, Any], bool]:
    """
    Sync model catalog with newly discovered models across all providers.
    Returns (catalog, was_updated).
    """
    global _last_auto_sync_time

    with _sync_lock:
        now = time.time()
        if not force and now - _last_auto_sync_time < 60:
            catalog = load_model_catalog(catalog_path)
            return catalog, False

        _last_auto_sync_time = now

        catalog = load_model_catalog(catalog_path)
        existing_models = catalog.get("models", [])
        existing_cli_models = {m.get("cli_model") for m in existing_models if m.get("cli_model")}
        existing_ids = {m.get("id") for m in existing_models if m.get("id")}
        existing_labels = {m.get("label") for m in existing_models if m.get("label")}

        all_candidates = discover_all_models()

        new_models_added = []
        for idx, candidate in enumerate(all_candidates):
            cli_m = candidate.get("cli_model")
            mid = candidate.get("id")
            mlabel = candidate.get("label")
            # If cli_model, id, or label is already present, skip to avoid alias clash
            if cli_m in existing_cli_models or mid in existing_ids or mlabel in existing_labels:
                continue

            existing_cli_models.add(cli_m)
            existing_ids.add(mid)
            existing_labels.add(mlabel)

            provider = candidate.get("provider")
            insert_pos = None
            # Try to insert before the next sibling from the same provider that already exists
            for next_cand in all_candidates[idx + 1:]:
                if next_cand.get("provider") != provider:
                    continue
                next_id = next_cand.get("id")
                next_cli = next_cand.get("cli_model")
                for existing_idx, existing_m in enumerate(existing_models):
                    if existing_m.get("provider") == provider and (
                        existing_m.get("id") == next_id or existing_m.get("cli_model") == next_cli
                    ):
                        insert_pos = existing_idx
                        break
                if insert_pos is not None:
                    break

            # Otherwise insert after the last model of the same provider
            if insert_pos is None:
                for existing_idx in range(len(existing_models) - 1, -1, -1):
                    if existing_models[existing_idx].get("provider") == provider:
                        insert_pos = existing_idx + 1
                        break

            if insert_pos is not None:
                existing_models.insert(insert_pos, candidate)
            else:
                existing_models.append(candidate)
            new_models_added.append(candidate)

        astra_updated = _refresh_astra_efforts(existing_models, all_candidates)
        if not new_models_added and not astra_updated:
            return catalog, False

        # Generate a new catalog_version to notify clients
        base_version = str(catalog.get("catalog_version", "1.0")).split(".auto.")[0]
        catalog["catalog_version"] = f"{base_version}.auto.{int(now)}"
        catalog["models"] = existing_models

        # Validate before saving
        validate_model_catalog(catalog)

        # Save to primary catalog path
        save_model_catalog(catalog_path, catalog)
        LOGGER.info(
            "Auto-synced %d new models (Astra 6.3 efforts updated: %s) into catalog %s: %s",
            len(new_models_added),
            astra_updated,
            catalog_path,
            [m["id"] for m in new_models_added],
        )

        # Refresh provider configurations across all backends
        configure_all_backends(catalog["models"])

        return catalog, True
