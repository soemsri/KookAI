"""DeepSeek Harness (`dsh`) CLI integration helpers for KookAI Local LLM models.

The helpers in this module are intentionally independent from FastAPI and
persistent application state so command construction, patch synthesis, and
stream parsing remain easy to test.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.parse
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from response_metrics import extract_usage_token_counts


DSH_CONVERSATION_PREFIX = "local_dsh_"
DSH_LOCAL_PROVIDER_ID = "kookai-local"
DSH_LOCAL_API_KEY_ENV = "KOOKAI_DSH_LOCAL_API_KEY"
DEFAULT_DSH_CONTEXT_WINDOW = 32768
DEFAULT_DSH_MAX_TOKENS = 8192
DEFAULT_DSH_STREAM_IDLE_TIMEOUT_MS = 1800000
DEFAULT_DSH_REASONING_EFFORT = "low"
VALID_DSH_REASONING_EFFORTS = {"low", "medium", "high", "xhigh"}
TRUTHY_DSH_ENV_VALUES = {"1", "true", "yes", "on"}

# Lightweight local harness profile (enabled for local endpoints via
# KOOKAI_DSH_LITE_HARNESS=1): keeps all core workspace file, search, shell, job,
# web_fetch, and todo tools while disabling multi-agent subagent/team
# orchestration, cloud-only DeepSeek web/account/telemetry plugins, and global
# skill / 64KB instruction dumps that consume >11K tokens and >4s boot time
# before turn 1 begins.
LITE_DSH_DISABLED_PLUGIN_IDS = (
    "agent-instructions",
    "skill",
    "skill-filesystem",
    "tool-skill",
    "subagent",
    "subagent-spawn-in-process",
    "subagent-fork-in-process",
    "tool-subagent",
    "tool-subagent-fork",
    "tool-subagent-control",
    "agent-team",
    "tool-agent-team",
    "ptc-runtime",
    "workflow-ptc",
    "tool-workflow",
    "goal",
    "goal-round-driver",
    "command-goal",
    "tool-goal",
    "plan-mode",
    "web-search-deepseek",
    "web-deepseek-api",
    "llm-deepseek",
    "llm-deepseek-account",
    "plugin-package-inventory-deepseek",
    "mcp-resources",
    "otel",
    "session-telemetry-otel",
)
LITE_DSH_PERSONA_PREFIX = "You are a coding agent powered by the {{model}} model."
LITE_DSH_PERSONA_SUFFIX = (
    "Respond directly to the user in the same language they used unless asked otherwise. "
    "Never output internal monologue, self-talk, or repeated planning sentences in assistant "
    "messages. For greetings or direct conversational questions that do not require inspecting "
    "or modifying workspace files, reply immediately without calling tools."
)


def dsh_session_id(conversation_id: Optional[str]) -> Optional[str]:
    """Extract the underlying DeepSeek Harness session ID from a KookAI conversation ID."""
    if conversation_id and conversation_id.startswith(DSH_CONVERSATION_PREFIX):
        session_id = conversation_id[len(DSH_CONVERSATION_PREFIX):].strip()
        return session_id or None
    return None


def make_dsh_conversation_id(session_id: str) -> str:
    """Wrap a DeepSeek Harness session ID in KookAI's local_dsh_ prefix."""
    return f"{DSH_CONVERSATION_PREFIX}{session_id}"


def _hidden_subprocess_kwargs() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    startupinfo_cls = getattr(subprocess, "STARTUPINFO", None)
    if startupinfo_cls is None:
        return {}
    startupinfo = startupinfo_cls()
    startupinfo.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        "startupinfo": startupinfo,
    }


def _is_runnable_dsh(path: str) -> bool:
    if not path:
        return False
    try:
        if not os.path.isfile(path):
            return False
        command = [path, "--version"]
        if os.name == "nt" and os.path.splitext(path)[1].lower() in {".cmd", ".bat"}:
            command = ["cmd.exe", "/d", "/s", "/c", *command]
        probe = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            **_hidden_subprocess_kwargs(),
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=1)
def resolve_dsh_executable() -> str:
    """Locate a runnable `dsh` executable or raise FileNotFoundError."""
    try:
        from cli_manager import resolve_cli_executable

        managed = resolve_cli_executable("dsh")
        if managed and _is_runnable_dsh(managed):
            return managed
    except Exception:
        pass

    configured = os.environ.get("DSH_CLI_PATH", "").strip()
    candidates = [
        os.path.expanduser(configured) if configured else None,
        shutil.which("dsh"),
        os.path.expanduser("~/.local/bin/dsh.cmd") if os.name == "nt" else None,
        os.path.expanduser("~/.local/bin/dsh.exe") if os.name == "nt" else None,
        os.path.expanduser("~/.local/bin/dsh"),
        os.path.expanduser("~/.local/node/bin/dsh"),
        os.path.expanduser("~/.npm-global/bin/dsh"),
        "/opt/homebrew/bin/dsh" if os.name != "nt" else None,
        "/usr/local/bin/dsh" if os.name != "nt" else None,
        "/usr/bin/dsh" if os.name != "nt" else None,
    ]

    checked: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        normalized = os.path.abspath(candidate)
        if normalized in checked:
            continue
        checked.add(normalized)
        if _is_runnable_dsh(normalized):
            return normalized

    raise FileNotFoundError(
        "No runnable DeepSeek Harness CLI (`dsh`) was found. Install `@deepseek-ai/dsh` or set DSH_CLI_PATH."
    )


def is_dsh_available() -> bool:
    """Return True if a runnable DeepSeek Harness executable is installed."""
    try:
        return bool(resolve_dsh_executable())
    except (FileNotFoundError, OSError):
        return False


def should_use_dsh_harness() -> bool:
    """Return True when KOOKAI_LOCAL_HARNESS selects `dsh` and `dsh` is runnable."""
    from qwen_backend import local_harness_mode

    return local_harness_mode() == "dsh" and is_dsh_available()


def dsh_permission_mode(target: str = "Sandbox") -> str:
    """Map KookAI execution target to a DeepSeek Harness permission preset."""
    if (target or "Sandbox").strip().lower() in {"real", "unrestricted"}:
        return "danger-full-access"
    return "workspace-write"


def _resolve_windows_node_dsh_launcher(dsh_path: str) -> Optional[list[str]]:
    """Bypass cmd.exe + npm .cmd shim when the underlying @deepseek-ai/dsh entry exists."""
    if os.name != "nt" or os.path.splitext(dsh_path)[1].lower() not in {".cmd", ".bat"}:
        return None
    shim_dir = os.path.dirname(os.path.abspath(dsh_path))
    bin_js = os.path.join(
        shim_dir, "node_modules", "@deepseek-ai", "dsh", "lib", "bin.js"
    )
    if not os.path.isfile(bin_js):
        return None
    sibling_node = os.path.join(shim_dir, "node.exe")
    node_exe = sibling_node if os.path.isfile(sibling_node) else shutil.which("node")
    if not node_exe or not os.path.isfile(node_exe):
        return None
    return [os.path.abspath(node_exe), os.path.realpath(bin_js)]


def build_dsh_command(
    dsh_path: str,
    patch_path: str,
    target: str = "Sandbox",
    conversation_id: Optional[str] = None,
    add_dirs: Optional[list[str]] = None,
) -> list[str]:
    """Build a headless DeepSeek Harness command that reads the task from stdin."""
    direct_launcher = _resolve_windows_node_dsh_launcher(dsh_path)
    command = [
        *(direct_launcher if direct_launcher is not None else [dsh_path]),
        "--profile",
        "headless",
        "--patch",
        patch_path,
        "--permission-mode",
        dsh_permission_mode(target),
        "--approval-policy",
        "never",
        "--json",
    ]
    session_id = dsh_session_id(conversation_id)
    if session_id:
        command.extend(["--session-id", session_id])
    seen_dirs: set[str] = set()
    for raw_dir in add_dirs or ():
        clean_dir = str(raw_dir or "").strip()
        if not clean_dir:
            continue
        norm_dir = os.path.abspath(clean_dir)
        if norm_dir in seen_dirs:
            continue
        seen_dirs.add(norm_dir)
        command.extend(["--add-dir", norm_dir])
    command.append("-")
    if (
        direct_launcher is None
        and os.name == "nt"
        and os.path.splitext(dsh_path)[1].lower() in {".cmd", ".bat"}
    ):
        command = ["cmd.exe", "/d", "/s", "/c", *command]
    return command


def _merge_no_proxy(existing: str, hosts: list[str]) -> str:
    entries = [item.strip() for item in (existing or "").split(",") if item.strip()]
    seen = {item.lower() for item in entries}
    for host in hosts:
        clean = (host or "").strip()
        if clean and clean.lower() not in seen:
            entries.append(clean)
            seen.add(clean.lower())
    return ",".join(entries)


def _resolve_undici_preload_uri(env: dict[str, str]) -> Optional[str]:
    configured = str(env.get("KOOKAI_DSH_UNDICI_PRELOAD", "") or "").strip()
    if configured.lower() in {"0", "false", "off", "none"}:
        return None
    candidate = (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".dsh" / "undici-long-context.mjs"
    )
    if candidate.is_file():
        return candidate.resolve().as_uri()
    return None


def build_dsh_environment(
    base_url: str,
    raw_model_id: str,
    api_key: str = "",
) -> dict[str, str]:
    """Build subprocess environment with isolated local key, proxy bypass, and undici preload."""
    del raw_model_id
    env = os.environ.copy()
    env[DSH_LOCAL_API_KEY_ENV] = (api_key or "").strip() or "local"
    env["NO_BROWSER"] = "1"
    env.setdefault("DSH_TELEMETRY_DISABLED", "1")
    compile_cache_opt = str(env.get("KOOKAI_DSH_COMPILE_CACHE", "") or "").strip().lower()
    if compile_cache_opt not in {"0", "false", "no", "off", "none"}:
        default_cache_dir = os.path.join(tempfile.gettempdir(), "kookai-dsh-compile-cache")
        env.setdefault("NODE_COMPILE_CACHE", default_cache_dir)

    bypass_hosts = ["127.0.0.1", "localhost"]
    parsed_host = urllib.parse.urlsplit(base_url or "").hostname
    if parsed_host:
        bypass_hosts.append(parsed_host)
    merged_no_proxy = _merge_no_proxy(
        env.get("NO_PROXY") or env.get("no_proxy") or "",
        bypass_hosts,
    )
    env["NO_PROXY"] = merged_no_proxy
    env["no_proxy"] = merged_no_proxy

    preload_uri = _resolve_undici_preload_uri(env)
    if preload_uri:
        existing_node_opts = str(env.get("NODE_OPTIONS", "") or "").strip()
        if "undici-long-context.mjs" not in existing_node_opts:
            import_flag = f"--import {preload_uri}"
            env["NODE_OPTIONS"] = (
                f"{existing_node_opts} {import_flag}".strip()
                if existing_node_opts
                else import_flag
            )
    return env


def _positive_int_env(env: dict[str, str], name: str, default: int) -> int:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _optional_int_env(env: dict[str, str], name: str, *, allow_zero: bool = False) -> Optional[int]:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return None
    try:
        parsed = int(raw)
    except ValueError:
        return None
    if allow_zero:
        return parsed if parsed >= 0 else None
    return parsed if parsed > 0 else None


def _optional_float_env(
    env: dict[str, str], name: str, *, min_value: float = 0.0, max_value: float = 1.0
) -> Optional[float]:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return None
    try:
        parsed = float(raw)
    except ValueError:
        return None
    return parsed if min_value < parsed < max_value else None


def _is_deepseek_v4_model(raw_model_id: str) -> bool:
    return "deepseek-v4" in (raw_model_id or "").lower()


def _is_magnitude_local_model(base_url: str, raw_model_id: str) -> bool:
    return "/inference/v1" in (base_url or "").lower() or (raw_model_id or "").startswith("local:")


def _is_qwen4_model(raw_model_id: str) -> bool:
    return "qwen4" in (raw_model_id or "").lower()


def _clean_affinity_session_id(session_id: Optional[str]) -> str:
    raw = str(session_id or "").strip()
    if not raw:
        return ""
    cleaned = "".join(ch for ch in raw if 32 <= ord(ch) < 127)
    return cleaned[:128]


def build_dsh_patch_document(
    base_url: str,
    raw_model_id: str,
    *,
    thinking: Optional[bool] = None,
    vision: Optional[bool] = None,
    env: Optional[dict[str, str]] = None,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build the DeepSeek Harness `--patch` overlay for a local OpenAI-compatible model."""
    from local_backend import (
        model_id_suggests_vision,
        resolve_local_thinking_override,
        resolve_local_vision_override,
    )

    source_env = env if env is not None else os.environ
    thinking_override = resolve_local_thinking_override(source_env)
    effective_thinking = False if thinking_override is False else thinking
    is_ds_v4 = _is_deepseek_v4_model(raw_model_id)
    is_magnitude = _is_magnitude_local_model(base_url, raw_model_id)
    is_qwen4 = _is_qwen4_model(raw_model_id)

    context_window = _positive_int_env(
        source_env,
        "KOOKAI_DSH_CONTEXT_WINDOW",
        1048576 if is_ds_v4 else DEFAULT_DSH_CONTEXT_WINDOW,
    )
    default_max_tokens = _optional_int_env(source_env, "KOOKAI_DSH_DEFAULT_MAX_TOKENS")
    if default_max_tokens is None and is_ds_v4 and not str(source_env.get("KOOKAI_DSH_MAX_TOKENS", "") or "").strip():
        default_max_tokens = 131072
    max_tokens = _positive_int_env(
        source_env, "KOOKAI_DSH_MAX_TOKENS", DEFAULT_DSH_MAX_TOKENS
    )
    timeout_ms = _optional_int_env(source_env, "KOOKAI_DSH_TIMEOUT_MS")
    if timeout_ms is None and is_ds_v4:
        timeout_ms = 2400000
    stream_idle_timeout_ms = _positive_int_env(
        source_env,
        "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS",
        DEFAULT_DSH_STREAM_IDLE_TIMEOUT_MS,
    )
    cache_retention = str(source_env.get("KOOKAI_DSH_CACHE_RETENTION", "") or "").strip()
    if not cache_retention and is_ds_v4:
        cache_retention = "long"
    max_request_image_bytes = _optional_int_env(source_env, "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES")
    if max_request_image_bytes is None and is_ds_v4:
        max_request_image_bytes = 41943040
    max_request_images = _optional_int_env(source_env, "KOOKAI_DSH_MAX_REQUEST_IMAGES")
    if max_request_images is None and is_ds_v4:
        max_request_images = 100
    retry_max_retries = _optional_int_env(
        source_env, "KOOKAI_DSH_RETRY_MAX_RETRIES", allow_zero=True
    )
    if retry_max_retries is None and is_ds_v4:
        retry_max_retries = 2
    thinking_format = (
        str(source_env.get("KOOKAI_DSH_THINKING_FORMAT", "") or "").strip().lower()
        or ("chat-template" if is_ds_v4 else "openai")
    )
    raw_effort = str(source_env.get("KOOKAI_DSH_REASONING_EFFORT", "") or "").strip().lower()
    effort = (
        raw_effort
        if raw_effort in VALID_DSH_REASONING_EFFORTS
        else DEFAULT_DSH_REASONING_EFFORT
    )

    vision_override = resolve_local_vision_override(source_env)
    supports_image = (
        vision_override
        if vision_override is not None
        else (bool(vision) if vision is not None else model_id_suggests_vision(raw_model_id))
    )

    model_entry: dict[str, Any] = {
        "id": raw_model_id,
        "name": f"{raw_model_id} (Local)",
        "contextWindow": context_window,
        "input": ["text", "image"] if supports_image else ["text"],
    }
    if default_max_tokens is None:
        model_entry["maxTokens"] = max_tokens

    default_model: dict[str, Any] = {
        "provider": DSH_LOCAL_PROVIDER_ID,
        "model": raw_model_id,
    }

    if thinking_format == "chat-template":
        thinking_key = (
            str(source_env.get("KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY", "") or "").strip()
            or "thinking"
        )
        compat: dict[str, Any] = {
            "supportsDeveloperRole": False,
            "maxTokensField": "max_tokens",
            "requiresReasoningContentOnAssistantMessages": True,
            "thinkingFormat": "chat-template",
            "chatTemplateKwargs": {
                thinking_key: {"$var": "thinking.enabled"},
                "reasoning_effort": {
                    "$var": "thinking.effort",
                    "omitWhenOff": True,
                },
            },
        }
        model_entry["reasoningEfforts"] = {
            "off": None,
            "low": "low",
            "medium": "medium",
            "high": "high",
        }
        default_model["reasoningEffort"] = (
            (effort if effective_thinking else "off")
            if effective_thinking is not None
            else effort
        )
    else:
        compat = {"supportsStore": False}
        if is_magnitude or is_qwen4:
            compat["supportsDeveloperRole"] = False
            compat["maxTokensField"] = "max_tokens"
        if effective_thinking is not None:
            compat["supportsReasoningEffort"] = True
            compat["thinkingFormat"] = thinking_format
            if is_magnitude:
                model_entry["reasoningEfforts"] = {
                    "off": "none",
                    "low": "low",
                    "medium": "high",
                    "high": "high",
                }
            elif is_qwen4:
                model_entry["reasoningEfforts"] = {
                    "off": "none",
                    "low": "low",
                    "medium": "high",
                    "high": "high",
                    "xhigh": "xhigh",
                }
            else:
                model_entry["reasoningEfforts"] = {
                    "off": "none",
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                }
            default_model["reasoningEffort"] = effort if effective_thinking else "off"

    provider_config: dict[str, Any] = {
        "displayName": "KookAI Local",
        "api": "openai-completions",
        "baseURL": base_url,
        "apiKeyEnv": DSH_LOCAL_API_KEY_ENV,
        "streamIdleTimeoutMs": stream_idle_timeout_ms,
        "compat": compat,
        "models": [model_entry],
    }
    clean_sid = _clean_affinity_session_id(session_id)
    if clean_sid:
        provider_config["headers"] = {"X-Session-Id": clean_sid}
    if default_max_tokens is not None:
        provider_config["defaultContextWindow"] = context_window
        provider_config["defaultMaxTokens"] = default_max_tokens
    if cache_retention:
        provider_config["cacheRetention"] = cache_retention
    if timeout_ms is not None:
        provider_config["timeoutMs"] = timeout_ms
    if max_request_image_bytes is not None:
        provider_config["maxRequestImageBytes"] = max_request_image_bytes
    if max_request_images is not None:
        provider_config["maxRequestImages"] = max_request_images
    if retry_max_retries is not None:
        provider_config["retryPolicy"] = {
            "mode": "normal",
            "maxRetries": retry_max_retries,
        }

    patch_entries: list[dict[str, Any]] = [
        {"id": "session-title-llm", "disabled": True},
        {
            "id": "llm-pi-ai",
            "config": {
                "providers": {
                    DSH_LOCAL_PROVIDER_ID: provider_config,
                }
            },
        },
        {"id": "agent-default-model", "config": default_model},
    ]

    compaction_config: dict[str, Any] = {}
    compaction_threshold = _optional_float_env(source_env, "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO")
    if compaction_threshold is not None:
        compaction_config["thresholdRatio"] = compaction_threshold
    compaction_headroom = _optional_int_env(source_env, "KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS")
    if compaction_headroom is not None:
        compaction_config["headroomTokens"] = compaction_headroom
    compaction_retain = _optional_float_env(source_env, "KOOKAI_DSH_COMPACTION_RETAIN_RATIO")
    if compaction_retain is not None:
        compaction_config["retainRatio"] = compaction_retain
    compaction_max_tokens = _optional_int_env(source_env, "KOOKAI_DSH_COMPACTION_MAX_TOKENS")
    if compaction_max_tokens is not None:
        compaction_config["maxTokens"] = compaction_max_tokens
    compaction_retries = _optional_int_env(source_env, "KOOKAI_DSH_COMPACTION_MAX_RETRIES", allow_zero=True)
    if compaction_retries is not None:
        compaction_config["compactionRetries"] = compaction_retries
        compaction_config["maxOverflowRetries"] = compaction_retries
    if compaction_config and "headroomTokens" not in compaction_config:
        # dsh-compaction-basic defaults headroomTokens to 65536, which throws
        # TargetPressureConfigError and disables auto-compaction whenever
        # (contextWindow - reservedCompletionTokens) <= 65536 (e.g. 32K/64K local models).
        effective_max_tokens = default_max_tokens if default_max_tokens is not None else max_tokens
        message_budget = context_window - effective_max_tokens
        if 1024 < message_budget <= 65536:
            compaction_config["headroomTokens"] = max(
                1024, min(context_window // 8, message_budget // 2)
            )
    if compaction_config:
        patch_entries.append({"id": "compaction-basic", "config": compaction_config})

    pruner_config: dict[str, Any] = {}
    prune_threshold = _optional_int_env(source_env, "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS")
    if prune_threshold is not None:
        pruner_config["thresholdChars"] = prune_threshold
    prune_head = _optional_int_env(source_env, "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS")
    if prune_head is not None:
        pruner_config["headChars"] = prune_head
    prune_tail = _optional_int_env(source_env, "KOOKAI_DSH_TOOL_PRUNE_TAIL_CHARS")
    if prune_tail is not None:
        pruner_config["tailChars"] = prune_tail
    if pruner_config:
        patch_entries.append({"id": "tool-result-pruner", "config": pruner_config})

    spill_inline_tokens = _optional_int_env(source_env, "KOOKAI_DSH_SPILL_MAX_INLINE_TOKENS")
    if spill_inline_tokens is not None:
        patch_entries.append(
            {"id": "spill-policy", "config": {"maxInlineTokens": spill_inline_tokens}}
        )

    lite_harness = (
        str(source_env.get("KOOKAI_DSH_LITE_HARNESS", "") or "").strip().lower()
        in TRUTHY_DSH_ENV_VALUES
    )
    if lite_harness:
        for plugin_id in LITE_DSH_DISABLED_PLUGIN_IDS:
            patch_entries.append({"id": plugin_id, "disabled": True})
        patch_entries.append(
            {
                "id": "system-prompt",
                "config": {
                    "personaPrefix": LITE_DSH_PERSONA_PREFIX,
                    "personaSuffix": LITE_DSH_PERSONA_SUFFIX,
                },
            }
        )

    return patch_entries


@contextmanager
def dsh_patch_file(
    base_url: str,
    raw_model_id: str,
    *,
    thinking: Optional[bool] = None,
    vision: Optional[bool] = None,
    env: Optional[dict[str, str]] = None,
    session_id: Optional[str] = None,
):
    """Write a temporary JSON-in-YAML `--patch` file and clean it up after invocation."""
    patch_doc = build_dsh_patch_document(
        base_url,
        raw_model_id,
        thinking=thinking,
        vision=vision,
        env=env,
        session_id=session_id,
    )
    with tempfile.TemporaryDirectory(prefix="kookai-dsh-patch-") as directory:
        patch_path = Path(directory) / "patch.yml"
        patch_path.write_text(json.dumps(patch_doc), encoding="utf-8")
        patch_path.chmod(0o600)
        yield str(patch_path)


def _format_dsh_reason_error(reason: Any) -> Optional[str]:
    if not isinstance(reason, dict):
        return None
    kind = reason.get("kind")
    if kind == "error":
        err = reason.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "").strip()
            msg = str(err.get("message") or "").strip()
            if code and msg:
                return f"{code}: {msg}"
            if msg or code:
                return msg or code
        if err:
            return str(err)
        return "DeepSeek Harness turn failed."
    if kind is not None and kind != "completed":
        msg = str(reason.get("message") or "").strip()
        return msg or str(kind)
    return None


def parse_dsh_stream_json(output: str) -> dict[str, Any]:
    """Parse newline-delimited JSON output from `dsh --profile headless --json`."""
    session_id: Optional[str] = None
    final_message = ""
    stop_reason: Optional[str] = None
    text_parts: list[str] = []
    errors: list[str] = []
    seen_errors: set[str] = set()
    step_input_tokens = 0
    step_output_tokens = 0
    saw_step_input = False
    saw_step_output = False
    fallback_usage: Optional[tuple[Optional[int], int]] = None

    def record_error(message: Optional[str]) -> None:
        clean = str(message or "").strip()
        if clean and clean not in seen_errors:
            seen_errors.add(clean)
            errors.append(clean)

    def record_reason(reason: Any) -> None:
        nonlocal stop_reason
        if isinstance(reason, dict):
            kind = str(reason.get("kind") or "").strip()
            if kind:
                stop_reason = kind

    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        event_session_id = event.get("sessionId") or event.get("session_id")
        if isinstance(event_session_id, str) and event_session_id.strip():
            session_id = event_session_id.strip()

        event_type = event.get("type")
        if event_type == "text":
            text = event.get("text")
            if isinstance(text, str) and text.strip():
                text_parts.append(text)
        elif event_type == "status" and event.get("phase") == "step_end":
            in_tok, out_tok = extract_usage_token_counts(event.get("usage"))
            if out_tok is not None:
                step_output_tokens += out_tok
                saw_step_output = True
            if in_tok is not None:
                step_input_tokens += in_tok
                saw_step_input = True
        elif event_type == "final":
            final_text = event.get("text")
            if isinstance(final_text, str) and final_text:
                final_message = final_text
            record_reason(event.get("reason"))
            record_error(_format_dsh_reason_error(event.get("reason")))
            in_tok, out_tok = extract_usage_token_counts(event.get("usage"))
            if out_tok is not None:
                fallback_usage = (in_tok, out_tok)
        elif event_type == "status" and event.get("phase") == "turn_end":
            record_reason(event.get("reason"))
            record_error(_format_dsh_reason_error(event.get("reason")))
            in_tok, out_tok = extract_usage_token_counts(event.get("usage"))
            if out_tok is not None:
                fallback_usage = (in_tok, out_tok)
        elif event_type == "error":
            record_error(event.get("message") or event.get("error"))

    if not final_message and text_parts:
        final_message = text_parts[-1]

    usage_summary: Optional[dict[str, int]] = None
    if saw_step_output and step_output_tokens > 0:
        usage_summary = {"output_tokens": step_output_tokens}
        if saw_step_input:
            usage_summary["input_tokens"] = step_input_tokens
    elif fallback_usage is not None:
        usage_summary = {"output_tokens": fallback_usage[1]}
        if fallback_usage[0] is not None:
            usage_summary["input_tokens"] = fallback_usage[0]

    return {
        "session_id": session_id,
        "final_message": final_message,
        "stop_reason": stop_reason,
        "errors": errors,
        "usage": usage_summary,
    }


def is_dsh_max_tokens_result(parsed: Optional[dict[str, Any]], stderr_text: str = "") -> bool:
    """Return True when a DSH run terminated solely because it hit `max-tokens`."""
    if not isinstance(parsed, dict):
        return False
    if (stderr_text or "").strip():
        # Ignore benign reasoning stderr lines (`dsh: reasoning:`) if any; real CLI
        # fatal errors emit `dsh: <message>` without `stop_reason == "max-tokens"`.
        non_reasoning_stderr = [
            ln.strip()
            for ln in (stderr_text or "").splitlines()
            if ln.strip() and not ln.strip().startswith("dsh: reasoning:")
        ]
        if non_reasoning_stderr and parsed.get("stop_reason") != "max-tokens":
            return False
    errors = [str(e).strip() for e in (parsed.get("errors") or ()) if str(e).strip()]
    if parsed.get("stop_reason") == "max-tokens":
        return not errors or errors == ["max-tokens"]
    return errors == ["max-tokens"]


def is_degenerate_repetition(text: str) -> bool:
    """Detect contiguous greedy token-repetition loops at the tail of an output.

    A greedy decoding loop with period `L` produces `... + P + P + P + P + P[:cut]`
    (even when truncated mid-sentence at `max_tokens`), which satisfies the exact
    shift identity `tail[-span:] == tail[-span - L : -L]` up to the final byte.
    """
    cleaned = (text or "").strip()
    if len(cleaned) < 160:
        return False

    tail = cleaned[-3000:]
    n = len(tail)
    max_period = min(600, n // 4)
    for period in range(8, max_period + 1):
        # Require at least 4 full periods (comparison span = 3 * period) and >= 120
        # shifted characters so normal markdown dividers or short lists never match.
        span = max(120, 3 * period)
        if span + period > n:
            continue
        if tail[-span:] == tail[-span - period : -period]:
            return True
    return False


def classify_dsh_progress_line(source: str, line: str) -> Optional[dict[str, str]]:
    """Map one `dsh --json` stdout/stderr line into a KookAI progress event."""
    clean = (line or "").strip()
    if not clean:
        return None
    if source == "stderr":
        lowered = clean.lower()
        kind = "error" if any(
            word in lowered
            for word in (
                "error",
                "failed",
                "unauthorized",
                "forbidden",
                "invalid",
                "econnrefused",
                "cannot",
                "not found",
                "does not exist",
                "timed out",
            )
        ) else "progress"
        return {"type": kind, "message": clean[:500]}

    try:
        event = json.loads(clean)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(event, dict):
        return None

    event_type = event.get("type")
    if event_type == "session":
        return {"type": "progress", "message": "DeepSeek Harness session started."}
    if event_type == "thinking":
        return {"type": "progress", "message": "DeepSeek Harness is thinking..."}
    if event_type == "text":
        return {"type": "progress", "message": "DeepSeek Harness is generating a response..."}
    if event_type == "tool_call":
        tool_name = str(event.get("tool") or "").strip()
        if tool_name:
            return {"type": "progress", "message": f"DeepSeek Harness is using {tool_name}."}
    if event_type == "tool_result" and event.get("status") == "error":
        return {
            "type": "progress",
            "message": "DeepSeek Harness tool reported an error; continuing...",
        }
    if event_type in {"status", "final"}:
        if event_type == "status" and event.get("phase") != "turn_end":
            return None
        reason = event.get("reason")
        if isinstance(reason, dict) and reason.get("kind") == "max-tokens":
            return {
                "type": "progress",
                "message": "DeepSeek Harness reached token limit; finalizing response...",
            }
        reason_err = _format_dsh_reason_error(reason)
        if reason_err:
            return {"type": "error", "message": reason_err[:500]}
    if event_type == "error":
        message = event.get("message") or event.get("error") or "DeepSeek Harness error."
        return {"type": "error", "message": str(message)[:500]}
    return None
