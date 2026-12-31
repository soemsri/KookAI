import os
import sys
import threading
from pathlib import Path
from typing import Optional
from dependency_bootstrap import ensure_python_requirements, ensure_video_binaries_warning

ensure_python_requirements(os.path.dirname(os.path.abspath(__file__)))
ensure_video_binaries_warning()

ENV_FILE_PATH = Path(__file__).parent / ".env"
LOCAL_ENV_RELOAD_KEYS = (
    "KOOKAI_LOCAL_LLM_URL",
    "KOOKAI_LOCAL_LLM_API_KEY",
    "KOOKAI_LOCAL_HARNESS",
    "KOOKAI_LOCAL_VISION",
    "KOOKAI_LOCAL_THINKING",
    "KOOKAI_LOCAL_DIRECT_HISTORY_CHARS",
    "KOOKAI_DSH_CONTEXT_WINDOW",
    "KOOKAI_DSH_MAX_TOKENS",
    "KOOKAI_DSH_DEFAULT_MAX_TOKENS",
    "KOOKAI_DSH_TIMEOUT_MS",
    "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS",
    "KOOKAI_DSH_CACHE_RETENTION",
    "KOOKAI_DSH_RETRY_MAX_RETRIES",
    "KOOKAI_DSH_THINKING_FORMAT",
    "KOOKAI_DSH_REASONING_EFFORT",
    "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES",
    "KOOKAI_DSH_MAX_REQUEST_IMAGES",
    "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO",
    "KOOKAI_DSH_COMPACTION_HEADROOM_TOKENS",
    "KOOKAI_DSH_COMPACTION_RETAIN_RATIO",
    "KOOKAI_DSH_COMPACTION_MAX_TOKENS",
    "KOOKAI_DSH_COMPACTION_MAX_RETRIES",
    "KOOKAI_DSH_TOOL_PRUNE_THRESHOLD_CHARS",
    "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS",
    "KOOKAI_DSH_TOOL_PRUNE_TAIL_CHARS",
    "KOOKAI_DSH_SPILL_MAX_INLINE_TOKENS",
    "KOOKAI_DSH_LITE_HARNESS",
)
# Every DGX 1214 setting participates in .env hot reload, including any future
# KOOKAI_DGX1214_* key (connection, DSH overrides, tunnel tuning).
LOCAL_ENV_RELOAD_PREFIXES = ("KOOKAI_DGX1214_", "KOOKAI_VELTRAQWEN4_", "KOOKAI_OCC4B_")


def _is_local_env_reload_key(key: str) -> bool:
    """Return True when a `.env` key belongs to either local model endpoint."""
    return key in LOCAL_ENV_RELOAD_KEYS or key.startswith(LOCAL_ENV_RELOAD_PREFIXES)


def _notify_dgx1214_env_changed() -> None:
    """Best-effort refresh of the DGX 1214 manager after local env changes."""
    try:
        notify_dgx1214_env_changed()
    except Exception as exc:
        logging.debug("DGX 1214 env-change notification failed: %s", exc)


_local_env_lock = threading.Lock()
_local_env_file_mtime_ns: Optional[int] = None
_local_env_file_keys: set[str] = set()


def _parse_env_lines(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in (text or "").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            k_str, v_str = k.strip(), v.strip()
            if k_str:
                parsed[k_str] = v_str
    return parsed


def _load_env_file():
    global _local_env_file_mtime_ns, _local_env_file_keys
    if ENV_FILE_PATH.exists():
        try:
            stat = ENV_FILE_PATH.stat()
            parsed = _parse_env_lines(ENV_FILE_PATH.read_text(encoding="utf-8"))
            for k_str, v_str in parsed.items():
                if not os.environ.get(k_str):
                    os.environ[k_str] = v_str
            _local_env_file_mtime_ns = stat.st_mtime_ns
            _local_env_file_keys = {k for k in parsed if _is_local_env_reload_key(k)}
        except Exception:
            pass

_load_env_file()


def reload_local_env_if_changed(env_path: Optional[Path] = None, force: bool = False) -> bool:
    """Hot-reload Local LLM `.env` settings when the file mtime changes."""
    global _local_env_file_mtime_ns, _local_env_file_keys
    target = env_path if env_path is not None else ENV_FILE_PATH
    with _local_env_lock:
        if not target.is_file():
            return False
        stat = target.stat()
        mtime_ns = stat.st_mtime_ns
        if not force and _local_env_file_mtime_ns == mtime_ns:
            return False
        parsed = _parse_env_lines(target.read_text(encoding="utf-8"))
        parsed_local = {k: v for k, v in parsed.items() if _is_local_env_reload_key(k)}
        for k, v in parsed_local.items():
            os.environ[k] = v
        for removed in (_local_env_file_keys - set(parsed_local.keys())):
            os.environ.pop(removed, None)
        _local_env_file_mtime_ns = mtime_ns
        _local_env_file_keys = set(parsed_local.keys())
        clear_local_discovery_cache()
        _notify_dgx1214_env_changed()
        return True


def _persist_local_env_var(key: str, value: str, env_path: Optional[Path] = None) -> None:
    """Update or insert a single Local LLM `.env` entry and refresh process state."""
    global _local_env_file_mtime_ns
    target = env_path if env_path is not None else ENV_FILE_PATH
    with _local_env_lock:
        lines: list[str] = []
        if target.is_file():
            lines = target.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        replaced = False
        for line in lines:
            stripped = line.strip()
            if "=" in line and not stripped.startswith("#"):
                k, _ = line.split("=", 1)
                if k.strip() == key:
                    if not replaced:
                        new_lines.append(f"{key}={value}")
                        replaced = True
                    continue
            new_lines.append(line)
        if not replaced:
            new_lines.append(f"{key}={value}")
        target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        os.environ[key] = value
        _local_env_file_mtime_ns = target.stat().st_mtime_ns
        if _is_local_env_reload_key(key):
            _local_env_file_keys.add(key)
        clear_local_discovery_cache()
        _notify_dgx1214_env_changed()

from video_processor import is_video_source, process_video_source, is_url, extract_video_target, WATCH_HELP_RESPONSE

import asyncio
import contextvars
import uvicorn
import subprocess
import shutil
import logging
import glob
import re
import json
import base64
import uuid
import queue
import urllib.parse
import urllib.request
import datetime
import time
import errno
import signal
from collections import deque
from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from pydantic import BaseModel
from typing import List, Optional, Any
from codex_backend import (
    CODEX_CONVERSATION_PREFIX,
    build_codex_command,
    classify_codex_progress_line,
    codex_session_id,
    configure_codex_catalog,
    fetch_codex_account_status,
    fetch_codex_rate_limits,
    hidden_subprocess_kwargs,
    is_codex_model,
    make_codex_conversation_id,
    normalize_codex_effort,
    normalize_codex_speed,
    parse_codex_jsonl,
    resolve_codex_executable,
    resolve_provider,
)
from claude_backend import (
    CLAUDE_CONVERSATION_PREFIX,
    LOCAL_CLAUDE_CONVERSATION_PREFIX,
    build_claude_command,
    build_claude_environment,
    build_claude_rate_limits,
    build_local_claude_command,
    build_local_claude_environment,
    classify_claude_progress_line,
    claude_session_id,
    configure_claude_catalog,
    is_claude_available,
    local_claude_session_id,
    make_claude_conversation_id,
    make_local_claude_conversation_id,
    normalize_claude_effort,
    parse_claude_stream_json,
    resolve_claude_executable,
    should_use_claude_local_harness,
)
from kimi_backend import (
    KIMI_CONVERSATION_PREFIX,
    build_kimi_command,
    classify_kimi_progress_line,
    configure_kimi_catalog,
    kimi_session_id,
    make_kimi_conversation_id,
    parse_kimi_stream_json,
    resolve_kimi_executable,
)
from grok_backend import (
    GROK_CONVERSATION_PREFIX,
    build_grok_command,
    classify_grok_progress_line,
    configure_grok_catalog,
    grok_session_id,
    make_grok_conversation_id,
    normalize_grok_effort,
    parse_grok_streaming_json,
    resolve_grok_executable,
)
from muse_backend import (
    MUSE_CONVERSATION_PREFIX,
    build_muse_command,
    classify_muse_progress_line,
    configure_muse_catalog,
    muse_session_id,
    make_muse_conversation_id,
    normalize_muse_effort,
    parse_muse_streaming_json,
    resolve_muse_executable,
)
from deepseek_backend import (
    DEEPSEEK_CONVERSATION_PREFIX,
    build_deepseek_command,
    classify_deepseek_progress_line,
    configure_deepseek_catalog,
    deepseek_session_id,
    make_deepseek_conversation_id,
    parse_deepseek_stream_json,
    resolve_deepseek_executable,
)
from zai_backend import (
    ZAI_CONVERSATION_PREFIX,
    build_zai_command,
    classify_zai_progress_line,
    configure_zai_catalog,
    make_zai_conversation_id,
    parse_zai_stream_json,
    resolve_zai_executable,
    zai_session_id,
)
from provider_usage import (
    PROVIDER_NAMES,
    PROVIDER_ORDER,
    STATUS_UNAVAILABLE,
    antigravity_signed_in,
    antigravity_token_paths,
    build_antigravity_providers,
    build_codex_provider,
    build_provider,
    fetch_claude_account_usage,
    fetch_deepseek_account_usage,
    fetch_grok_account_usage,
    fetch_kimi_account_usage,
    fetch_muse_account_status,
    fetch_zai_account_usage,
    parse_antigravity_quota_summary,
    provider_from_claude_cli_snapshot,
    read_macos_antigravity_credential,
    read_windows_antigravity_credential,
)
from cli_manager import (
    acquire_session_lock,
    auto_install_missing,
    get_active_session_locks,
    get_cli_statuses,
    get_prioritized_providers,
    get_session_lock_info,
    install_cli,
    launch_cli_login,
    record_provider_failure,
    record_provider_success,
    release_session_lock,
    release_session_lock_by_task,
    reset_session_locks,
    resolve_cli_executable as resolve_managed_cli_executable,
)
from model_catalog import (
    ModelCatalogError,
    load_model_catalog,
    public_model_catalog,
    resolve_catalog_model,
    save_model_catalog,
)
from model_discovery import sync_model_catalog
from local_backend import (
    LocalRequestCancelled,
    base_url as local_llm_base_url,
    clear_discovery_cache as clear_local_discovery_cache,
    clear_last_local_metrics,
    complete_local,
    discover_local_models,
    get_last_local_metrics,
    normalize_base_url as normalize_local_base_url,
)
from response_metrics import (
    build_response_metrics,
    extract_usage_token_counts,
    normalize_response_metrics,
)
from qwen_backend import (
    QWEN_CONVERSATION_PREFIX,
    build_qwen_command,
    build_qwen_environment,
    classify_qwen_progress_line,
    is_qwen_available,
    local_harness_mode,
    make_qwen_conversation_id,
    parse_qwen_stream_json,
    qwen_session_id,
    qwen_generation_environment,
    resolve_qwen_executable,
    should_use_qwen_harness,
)
from dsh_backend import (
    DSH_CONVERSATION_PREFIX,
    build_dsh_command,
    build_dsh_environment,
    classify_dsh_progress_line,
    dsh_patch_file,
    dsh_session_id,
    is_degenerate_repetition,
    is_dsh_available,
    is_dsh_max_tokens_result,
    make_dsh_conversation_id,
    parse_dsh_stream_json,
    resolve_dsh_executable,
    should_use_dsh_harness,
)
from dgx1214_backend import (
    discover_models as discover_dgx1214_models,
    dgx1214_connection,
    dsh_env as dgx1214_dsh_env,
    notify_env_changed as notify_dgx1214_env_changed,
    start_manager as start_dgx1214_manager,
)
from veltraqwen4_backend import (
    LOCAL_ENDPOINT_ID as VELTRAQWEN4_LOCAL_ENDPOINT_ID,
    api_key as veltraqwen4_api_key,
    base_url as veltraqwen4_base_url,
    discover_models as discover_veltraqwen4_models,
    dsh_env as veltraqwen4_dsh_env,
    use_harness as veltraqwen4_use_harness,
)
from occ4b_backend import (
    LOCAL_ENDPOINT_ID as OCC4B_LOCAL_ENDPOINT_ID,
    api_key as occ4b_api_key,
    base_url as occ4b_base_url,
    discover_models as discover_occ4b_models,
    dsh_env as occ4b_dsh_env,
    use_harness as occ4b_use_harness,
)
from profile_manager import (
    create_profile,
    delete_profile,
    get_default_profile,
    get_profile,
    get_profile_scoped_env,
    list_profiles,
    set_default_profile,
    update_profile_status,
)

# Configure logging
logging.basicConfig(level=logging.INFO)

import getpass
# Get system username and home directory dynamically
SYSTEM_USER = getpass.getuser()
HOME_DIR = os.path.expanduser("~")

# Base data directory for KookAI settings & pairing configs
GEMINI_DATA_DIR = os.path.join(HOME_DIR, ".gemini")
ANTIGRAVITY_DATA_DIR = os.path.join(GEMINI_DATA_DIR, "kookai")
ANTIGRAVITY_CLI_DIR = os.path.join(GEMINI_DATA_DIR, "antigravity-cli")
KOOKAI_CLI_DIR = os.path.join(GEMINI_DATA_DIR, "kookai-cli")
LEGACY_ANTIGRAVITY_DATA_DIR = os.path.join(GEMINI_DATA_DIR, "antigravity")
LEGACY_ANTIGRAVITY_CLI_DIR = os.path.join(GEMINI_DATA_DIR, "antigravity-cli")
def _dedupe_cli_dirs(dirs: List[str]) -> List[str]:
    seen = set()
    unique = []
    for directory in dirs:
        if not directory:
            continue
        norm = os.path.normcase(os.path.abspath(directory))
        if norm not in seen:
            seen.add(norm)
            unique.append(directory)
    return unique


ALL_ANTIGRAVITY_CLI_DIRS = _dedupe_cli_dirs([
    ANTIGRAVITY_CLI_DIR,
    LEGACY_ANTIGRAVITY_CLI_DIR,
    KOOKAI_CLI_DIR,
    ANTIGRAVITY_DATA_DIR,
    LEGACY_ANTIGRAVITY_DATA_DIR,
])
DESKTOP_DIR = os.path.join(HOME_DIR, "Desktop")
if os.name == "nt":
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders")
        path, _ = winreg.QueryValueEx(key, "Desktop")
        winreg.CloseKey(key)
        resolved_desktop = os.path.expandvars(path)
        if os.path.exists(resolved_desktop):
            DESKTOP_DIR = resolved_desktop
    except Exception as e:
        logging.error(f"Failed to resolve Windows Desktop user shell folder: {e}")
APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _configured_project_roots() -> tuple[str, ...]:
    configured = os.environ.get("KOOKAI_PROJECTS_ROOTS", "")
    if configured:
        candidates = configured.split(os.pathsep)
    else:
        parent_dir = os.path.dirname(APP_DIR)
        candidates = [parent_dir, DESKTOP_DIR] if parent_dir else [DESKTOP_DIR]
    roots = []
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue
        root = os.path.abspath(os.path.expanduser(os.path.expandvars(candidate)))
        if root not in roots and os.path.isdir(root):
            roots.append(root)
    return tuple(roots)


PROJECTS_ROOTS = _configured_project_roots()
CUSTOM_PROJECTS_FILE = os.environ.get(
    "KOOKAI_CUSTOM_PROJECTS_FILE",
    os.path.join(ANTIGRAVITY_DATA_DIR, "custom_projects.json"),
)
custom_projects_lock = threading.Lock()
BUILTIN_MODEL_CATALOG_PATH = os.path.join(
    APP_DIR,
    "model_catalog.json",
)
MODEL_CATALOG_PATH = os.environ.get(
    "KOOKAI_MODEL_CATALOG_PATH",
    os.path.join(ANTIGRAVITY_DATA_DIR, "model_catalog.json"),
)


def resolve_writable_model_catalog_path() -> str:
    if os.path.isfile(MODEL_CATALOG_PATH):
        return MODEL_CATALOG_PATH
    if os.path.isfile(BUILTIN_MODEL_CATALOG_PATH):
        try:
            target_dir = os.path.dirname(os.path.abspath(MODEL_CATALOG_PATH))
            if target_dir:
                os.makedirs(target_dir, exist_ok=True)
            shutil.copyfile(BUILTIN_MODEL_CATALOG_PATH, MODEL_CATALOG_PATH)
            return MODEL_CATALOG_PATH
        except Exception as exc:
            logging.debug("Could not copy builtin model catalog to %s: %s", MODEL_CATALOG_PATH, exc)
    return MODEL_CATALOG_PATH


_skip_local_discovery_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_skip_local_discovery_var", default=False
)


def load_runtime_model_catalog() -> dict:
    catalog_path = (
        MODEL_CATALOG_PATH
        if os.path.isfile(MODEL_CATALOG_PATH)
        else BUILTIN_MODEL_CATALOG_PATH
    )
    catalog = load_model_catalog(catalog_path)
    # Local inventory is host-specific and refreshed without persisting it.
    reload_local_env_if_changed()
    if _skip_local_discovery_var.get():
        local_models = []
    else:
        # Both local endpoints stay under provider "local" so existing clients and
        # provider failover semantics keep working; local_endpoint picks the route.
        local_models = list(discover_local_models() or ())
        local_models.extend(discover_dgx1214_models() or ())
        local_models.extend(discover_veltraqwen4_models() or ())
        local_models.extend(discover_occ4b_models() or ())
    catalog["models"] = [m for m in catalog["models"] if m["provider"] != "local"] + local_models
    configure_codex_catalog(catalog["models"])
    configure_claude_catalog(catalog["models"])
    configure_kimi_catalog(catalog["models"])
    configure_grok_catalog(catalog["models"])
    configure_muse_catalog(catalog["models"])
    configure_deepseek_catalog(catalog["models"])
    configure_zai_catalog(catalog["models"])
    return catalog

def migrate_legacy_data_dir(old_path: str, new_path: str):
    if old_path == new_path or os.path.exists(new_path) or not os.path.exists(old_path):
        return
    try:
        import shutil
        shutil.copytree(old_path, new_path)
        logging.info(f"Migrated legacy data directory from {old_path} to {new_path}")
    except Exception as e:
        logging.error(f"Failed to migrate legacy data directory from {old_path} to {new_path}: {e}")

migrate_legacy_data_dir(LEGACY_ANTIGRAVITY_DATA_DIR, ANTIGRAVITY_DATA_DIR)
migrate_legacy_data_dir(LEGACY_ANTIGRAVITY_CLI_DIR, ANTIGRAVITY_CLI_DIR)

# A CLI is considered stuck only after this many seconds without output.
# Set to 0 to disable the inactivity timeout.
AGY_CLI_TIMEOUT = int(os.environ.get("AGY_CLI_TIMEOUT", "1800"))
# Optional hard ceiling for a single CLI run. Zero keeps legitimately long,
# active jobs running without an arbitrary wall-clock cutoff.
AGY_CLI_MAX_RUNTIME = int(os.environ.get("AGY_CLI_MAX_RUNTIME", "0"))
AGY_CLI_MAX_CAPTURE_CHARS = int(os.environ.get("AGY_CLI_MAX_CAPTURE_CHARS", "200000"))
# agy `--print-timeout` is an optional hard wall-clock cutoff; `0` waits until
# the turn completes (per `agy --help`), while AGY_CLI_TIMEOUT + disk activity
# probing still terminates genuinely hung processes.
AGY_PRINT_TIMEOUT = os.environ.get("AGY_PRINT_TIMEOUT", "0")
# Only retry `--continue` / fresh-session lock recovery when agy failed during
# initial startup/resume, never after a multi-minute active turn.
AGY_RECOVERY_MAX_ELAPSED_SECONDS = float(
    os.environ.get("KOOKAI_AGY_RECOVERY_MAX_ELAPSED", "90")
)
# Skip blind cross-provider prompt replay when the primary CLI already executed
# actively for minutes, avoiding duplicate workspace mutations and masking real errors.
FAILOVER_MAX_PRIMARY_ELAPSED_SECONDS = float(
    os.environ.get("KOOKAI_FAILOVER_MAX_ELAPSED_SECONDS", "120")
)
AGY_RELOAD = os.environ.get("AGY_RELOAD", "0").lower() in ("1", "true", "yes", "on")
CLI_STATUS_TIMEOUT_SECONDS = float(
    os.environ.get("KOOKAI_CLI_STATUS_TIMEOUT", "15")
)

app = FastAPI(title="KookAI Workspace Chat Client")


class AgentCommandTimeout(subprocess.TimeoutExpired):
    def __init__(self, cmd, timeout, reason, output=None, stderr=None):
        super().__init__(cmd, timeout, output=output, stderr=stderr)
        self.reason = reason


def cli_timeout_message(cli_name: str, exc: subprocess.TimeoutExpired) -> str:
    if getattr(exc, "reason", "idle") == "max_runtime":
        return (
            f"⏱️ **Timeout Error**: The request to `{cli_name}` CLI exceeded "
            f"the configured {exc.timeout}-second maximum runtime."
        )
    return (
        f"⏱️ **Timeout Error**: The `{cli_name}` CLI produced no output for "
        f"{exc.timeout} seconds and was stopped because it may be stuck."
    )


TUNNEL_ALLOWED_EXACT_PATHS = {
    "/api/pair",
    "/api/models",
    "/api/models/sync",
    "/api/projects",
    "/api/harness/profiles",
    "/api/chat-history",
    "/api/chat",
    "/api/chat-tasks",
    "/api/chat-tasks/batch",
    "/api/chat-tasks/cancel",
    "/api/upload-media",
    "/api/usage-limits",
    "/api/media",
}

TUNNEL_ALLOWED_PREFIXES = (
    "/api/conversation/",
    "/api/chat-tasks/",
    "/api/media/",
)


def is_tunnel_host(host: str) -> bool:
    return "trycloudflare.com" in (host or "").lower()


def is_tunnel_allowed_path(path: str) -> bool:
    if path in TUNNEL_ALLOWED_EXACT_PATHS:
        return True
    return any(path.startswith(prefix) for prefix in TUNNEL_ALLOWED_PREFIXES)


_tunnel_block_page_cache = None


def get_tunnel_block_page() -> str:
    """Return a silent branded page for blocked tunnel web requests."""
    global _tunnel_block_page_cache
    if _tunnel_block_page_cache is not None:
        return _tunnel_block_page_cache

    icon_data_uri = ""
    icon_path = os.path.join(APP_DIR, "static", "kookai-icon.png")
    try:
        with open(icon_path, "rb") as f:
            icon_data_uri = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
    except Exception as e:
        logging.warning(f"Failed to load tunnel block icon: {e}")

    _tunnel_block_page_cache = f'''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="robots" content="noindex,nofollow">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: #0f172a;
    }}
    body {{
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    img {{
      width: 96px;
      height: 96px;
      object-fit: contain;
      opacity: 0.92;
    }}
  </style>
</head>
<body>{f'<img src="{icon_data_uri}" alt="">' if icon_data_uri else ''}</body>
</html>'''
    return _tunnel_block_page_cache


@app.middleware("http")
async def block_web_client_from_tunnel(request: Request, call_next):
    """Expose Cloudflare Quick Tunnel to paired mobile API calls only."""
    host = request.headers.get("host", "")
    if is_tunnel_host(host) and not is_tunnel_allowed_path(request.url.path):
        response = HTMLResponse(content=get_tunnel_block_page(), status_code=404)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
        return response
    return await call_next(request)

# Ensure static directory exists
os.makedirs("static", exist_ok=True)

import socket
import threading
import random

# Persistent Host ID retrieval
def get_or_create_host_id():
    path = os.path.join(ANTIGRAVITY_DATA_DIR, "host_id.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path, "r") as f:
            return f.read().strip()
    host_id = f"host_{SYSTEM_USER}_{uuid.uuid4().hex[:12]}"
    with open(path, "w") as f:
        f.write(host_id)
    return host_id

# Global state for dynamic URL
public_url = ""
local_ip_addr = ""

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

# Worker dynamic registry URL. Keep the deployed worker hostname stable unless
# that Cloudflare Worker is renamed/deployed separately.
REGISTRY_WORKER_URL = os.environ.get("REGISTRY_WORKER_URL", "https://antigravity-pairing-broker.rangsarn.workers.dev")

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def resolve_tunnel_command(target_url: str = "http://127.0.0.1:8080") -> tuple[list[str], bool]:
    """Return (cmd, use_shell) for launching Cloudflare Quick Tunnel non-interactively."""
    cloudflared_bin = shutil.which("cloudflared")
    if not cloudflared_bin and os.name == "nt":
        for candidate in (
            os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "cloudflared", "cloudflared.exe"),
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "cloudflared", "cloudflared.exe"),
        ):
            if os.path.isfile(candidate):
                cloudflared_bin = candidate
                break
    if cloudflared_bin:
        return [cloudflared_bin, "tunnel", "--no-autoupdate", "--url", target_url], False
    return ["npx", "--yes", "wrangler", "tunnel", "quick-start", target_url], (os.name == "nt")


def extract_tunnel_public_url(line: str) -> Optional[str]:
    """Extract a Quick Tunnel or Localtunnel public origin from a log line."""
    clean = _ANSI_ESCAPE_RE.sub("", line or "")
    if "trycloudflare.com" in clean:
        url_match = re.search(r"https?://(?!api\.)[a-zA-Z0-9-]+\.trycloudflare\.com", clean)
        if url_match:
            parsed = urllib.parse.urlparse(url_match.group(0).strip())
            return f"{parsed.scheme}://{parsed.netloc}"
    elif "your url is:" in clean.lower():
        url_match = re.search(r"https?://[^\s|]+", clean)
        if url_match:
            parsed = urllib.parse.urlparse(url_match.group(0).strip())
            if parsed.scheme and parsed.netloc:
                return f"{parsed.scheme}://{parsed.netloc}"
    return None


def start_localtunnel():
    global public_url, local_ip_addr
    local_ip_addr = get_local_ip()
    host_id = get_or_create_host_id()
    
    logging.info("Starting Cloudflare Tunnel...")
    
    def run_tunnel():
        global public_url
        import time
        while True:
            proc = None
            try:
                cmd, use_shell = resolve_tunnel_command("http://127.0.0.1:8080")
                tunnel_env = os.environ.copy()
                tunnel_env.setdefault("CI", "true")
                tunnel_env.setdefault("npm_config_yes", "true")
                logging.info("Launching Cloudflare Tunnel subprocess: %s", cmd[0])
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    shell=use_shell,
                    env=tunnel_env,
                )
                for line in iter(proc.stdout.readline, ''):
                    logging.info(f"[Tunnel] {line.strip()}")
                    extracted = extract_tunnel_public_url(line)
                    if extracted:
                        public_url = extracted
                        logging.info(f"Cloudflare Tunnel started successfully! Public URL: {public_url}")
                        # Update Worker Registry with current local IP dynamically
                        update_registry(host_id, public_url, get_local_ip())
                return_code = proc.wait()
                logging.warning(f"Tunnel subprocess exited with code {return_code}. Restarting in 5 seconds...")
            except Exception as e:
                logging.error(f"Error running tunnel: {e}. Retrying in 5 seconds...")
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            time.sleep(5)
        
    threading.Thread(target=run_tunnel, daemon=True).start()


def update_registry(host_id, url, local_ip) -> bool:
    import urllib.request
    import json
    data = {
        "host_id": host_id,
        "url": url,
        "local_ip": local_ip
    }
    req = urllib.request.Request(
        f"{REGISTRY_WORKER_URL}/update-host",
        data=json.dumps(data).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        },
        method="POST"
    )
    import ssl
    context = ssl._create_unverified_context()
    try:
        with urllib.request.urlopen(req, timeout=5, context=context) as res:
            logging.info(f"Updated host URL on Worker Registry: {res.read().decode().strip()}")
            return 200 <= getattr(res, "status", 200) < 300
    except Exception as e:
        logging.error(f"Failed to update registry: {e}")
        return False

def periodic_registry_update():
    import time
    global public_url
    last_registered_ip = ""
    last_registered_url = ""
    last_update_time = 0.0
    while True:
        try:
            current_ip = get_local_ip()
            now = time.time()
            # Force update registry if URL/IP changed, or at least once every 10 minutes (600s) to refresh TTL
            if public_url and (current_ip != last_registered_ip or public_url != last_registered_url or (now - last_update_time) > 600):
                host_id = get_or_create_host_id()
                if update_registry(host_id, public_url, current_ip):
                    last_registered_ip = current_ip
                    last_registered_url = public_url
                    last_update_time = now
        except Exception as e:
            logging.error(f"Error in periodic registry update: {e}")
        time.sleep(30)

# Global active pairing pins mapping: pin -> expiry
ACTIVE_PINS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "active_pins.json")

def load_active_pins() -> dict:
    if os.path.exists(ACTIVE_PINS_FILE):
        try:
            with open(ACTIVE_PINS_FILE, "r") as f:
                return json.load(f)
        except:
            pass
    return {}

def save_active_pins(pins: dict):
    try:
        with open(ACTIVE_PINS_FILE, "w") as f:
            json.dump(pins, f)
    except Exception as e:
        logging.error(f"Failed to save active pins: {e}")

# Authorized devices (device_uuid -> device_name)
AUTHORIZED_DEVICES_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "authorized_devices.json")
authorized_devices = {}

if os.path.exists(AUTHORIZED_DEVICES_FILE):
    try:
        with open(AUTHORIZED_DEVICES_FILE, "r") as f:
            authorized_devices = json.load(f)
    except:
        pass

def save_authorized_devices():
    with open(AUTHORIZED_DEVICES_FILE, "w") as f:
        json.dump(authorized_devices, f)

# Helper to verify device authorization
def verify_authorization(request: Request):
    auth_header = request.headers.get("Authorization")
    token = None
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ")[1]
    else:
        token = request.query_params.get("token")
        
    if token:
        for dev_uuid, dev_info in authorized_devices.items():
            if dev_info.get("token") == token:
                return True
        raise HTTPException(status_code=401, detail="Unauthorized device token")
    
    # Allow localhost requests without token
    client_host = request.client.host if request.client else ""
    if client_host in ["127.0.0.1", "localhost", "::1"]:
        return True

    
    raise HTTPException(status_code=401, detail="Missing or invalid authorization header")

class PairRequest(BaseModel):
    device_name: str
    pin: str
    device_uuid: str


class CreateProjectRequest(BaseModel):
    name: str


class AddProjectFolderRequest(BaseModel):
    path: str
    name: Optional[str] = None


MODEL_CATALOG_REFRESH_SECONDS = 60
MODEL_CATALOG_WAIT_SECONDS = 3
_model_catalog_sync_task: Optional[asyncio.Task] = None
_model_catalog_sync_path: Optional[str] = None
_last_models_sync_check_time: float = 0.0


def model_catalog_sync_task(*, force: bool = False) -> Optional[asyncio.Task]:
    """Share discovery across app launches, manual refreshes and server timers.

    The coordinator owns the cooldown, so every actual worker is forced. A
    manual refresh can therefore never join a worker that merely skips work
    because of the lower-level discovery cache.
    """
    global _model_catalog_sync_task, _model_catalog_sync_path
    catalog_target = resolve_writable_model_catalog_path()
    task = _model_catalog_sync_task
    same_path = _model_catalog_sync_path == catalog_target
    if same_path and task is not None and not task.done():
        return task
    if (
        not force
        and same_path
        and time.monotonic() - _last_models_sync_check_time < MODEL_CATALOG_REFRESH_SECONDS
    ):
        return None

    task = asyncio.create_task(asyncio.to_thread(
        sync_model_catalog, catalog_target, force=True,
    ))
    _model_catalog_sync_task = task
    _model_catalog_sync_path = catalog_target

    def completed(done: asyncio.Task) -> None:
        global _last_models_sync_check_time
        if done.cancelled():
            return
        if _model_catalog_sync_task is done:
            _last_models_sync_check_time = time.monotonic()
        # Retrieve exceptions even if all HTTP callers timed out/disconnected.
        error = done.exception()
        if error is not None:
            logging.warning("Model catalog refresh failed; retaining cached models: %s", error)

    task.add_done_callback(completed)
    return task


async def periodic_model_catalog_sync_loop(interval_seconds: int = 1800):
    """Periodically check for newly released or cached models in the background."""
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            catalog, updated = await asyncio.shield(model_catalog_sync_task(force=True))
            if updated:
                logging.info(
                    "Background sync updated model catalog to version %s (%d models)",
                    catalog["catalog_version"],
                    len(catalog["models"]),
                )
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logging.debug("Periodic model catalog sync encountered error: %s", exc)


@app.on_event("startup")
async def startup_event():
    # Start the DGX 1214 tunnel manager before catalog sync so its models can be
    # discovered. Disabled DGX deployments are a no-op; startup must not fail.
    try:
        start_dgx1214_manager()
    except Exception as exc:
        logging.warning("DGX 1214 manager failed to start; continuing without it: %s", exc)

    # Auto-sync model catalog with newly discovered models from providers on boot
    try:
        await asyncio.shield(model_catalog_sync_task(force=True))
    except Exception as exc:
        logging.warning("Initial model catalog sync failed: %s", exc)

    catalog = load_runtime_model_catalog()
    logging.info(
        "Loaded model catalog %s with %s enabled models",
        catalog["catalog_version"],
        sum(1 for model in catalog["models"] if model["enabled"]),
    )
    asyncio.create_task(periodic_model_catalog_sync_loop())
    async def _warm_real_conversation_cache():
        try:
            await asyncio.to_thread(get_real_conversations)
        except Exception as exc:
            logging.debug("Initial conversation summary cache warmup failed: %s", exc)
    asyncio.create_task(_warm_real_conversation_cache())
    requirements_path = os.path.join(APP_DIR, "requirements.txt")
    cli_statuses = await asyncio.to_thread(
        auto_install_missing,
        requirements_path,
    )
    for cli_status in cli_statuses:
        log_method = logging.info if cli_status["installed"] else logging.warning
        log_method(
            "CLI requirement %s: %s%s",
            cli_status["id"],
            cli_status["status"],
            f" ({cli_status['message']})" if cli_status["message"] else "",
        )
    start_localtunnel()
    threading.Thread(target=periodic_registry_update, daemon=True).start()
    try:
        from video_processor import load_all_whisper_keys
        whisper_keys = load_all_whisper_keys()
        if whisper_keys:
            logging.info("Whisper transcription active with %d API key(s)", len(whisper_keys))
        else:
            logging.warning(
                "\n"
                "================================================================================\n"
                "⚠️  [Whisper API Key Missing] ⚠️\n"
                "--------------------------------------------------------------------------------\n"
                "ไม่พบ Whisper API Key สำหรับการถอดเสียงวิดีโอ (Video Transcription) ในไฟล์ .env\n\n"
                "💡 วิธีสมัครและสร้าง API Key ฟรี:\n"
                "1. สมัคร/เข้าสู่ระบบ Groq Console (ฟรี 100%): https://console.groq.com/keys\n"
                "2. กด 'Create API Key' แล้วคัดลอก Key ที่ได้ (ขึ้นต้นด้วย gsk_...)\n\n"
                "⚙️ วิธีการบันทึก Config:\n"
                "วิธีที่ 1: เพิ่มบรรทัดนี้ลงในไฟล์ .env ในโฟลเดอร์นี้\n"
                "   GROQ_API_KEY=gsk_your_key_here\n\n"
                "วิธีที่ 2: ตั้งค่าผ่านเมนู Settings ของเซิร์ฟเวอร์ หรือแอปมือถือ KookAI ได้ทันที\n"
                "================================================================================"
            )
    except Exception as w_err:
        logging.warning("Failed to check Whisper API keys: %s", w_err)

@app.get("/api/pairing-code")
async def get_pairing_code():
    host_id = get_or_create_host_id()
    pin = f"{random.randint(100000, 999999)}"
    expiry = int(datetime.datetime.now().timestamp()) + 120
    active_pins = load_active_pins()
    active_pins[pin] = expiry
    save_active_pins(active_pins)
    
    # Register pin on worker KV
    import urllib.request
    import json
    host_url = public_url or f"http://{local_ip_addr}:8080"
    data = {
        "pin": pin,
        "host_id": host_id,
        "url": host_url,
        "local_ip": local_ip_addr
    }
    req = urllib.request.Request(
        f"{REGISTRY_WORKER_URL}/register-pin",
        data=json.dumps(data).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        },
        method="POST"
    )
    import ssl
    context = ssl._create_unverified_context()
    try:
        with urllib.request.urlopen(req, timeout=5, context=context) as res:
            logging.info(f"Registered pairing PIN {pin} on Worker Registry.")
    except Exception as e:
        logging.error(f"Failed to register pairing PIN: {e}")
        
    return JSONResponse(content={"pin": pin, "host_id": host_id, "pairing_url": host_url, "pairing_deep_link": f"kookai://pair?pin={pin}"})

@app.post("/api/pair")
async def pair_device(req: PairRequest):
    pin = req.pin.strip()
    now = int(datetime.datetime.now().timestamp())
    active_pins = load_active_pins()
    if pin not in active_pins or active_pins[pin] < now:
        raise HTTPException(status_code=403, detail="PIN expired or invalid")
        
    device_uuid = req.device_uuid
    token = uuid.uuid4().hex
    authorized_devices[device_uuid] = {
        "name": req.device_name,
        "paired_at": now,
        "token": token
    }
    save_authorized_devices()
    if pin in active_pins:
        del active_pins[pin]
    save_active_pins(active_pins)
    
    return JSONResponse(content={
        "status": "success",
        "token": token,
        "host_id": get_or_create_host_id()
    })


def can_manage_cli_connections(request: Request) -> bool:
    client_host = request.client.host if request.client else ""
    return client_host in {"127.0.0.1", "localhost", "::1"}


def verify_cli_admin(request: Request):
    if not can_manage_cli_connections(request):
        raise HTTPException(
            status_code=403,
            detail="Local access is required to manage CLI connections",
        )


@app.get("/api/cli/status")
async def get_cli_status(request: Request):
    verify_cli_admin(request)
    requirements_path = os.path.join(APP_DIR, "requirements.txt")
    try:
        statuses = await asyncio.wait_for(
            asyncio.to_thread(get_cli_statuses, requirements_path),
            timeout=CLI_STATUS_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="CLI status check timed out. Retry after the current CLI process finishes.",
        ) from exc
    return JSONResponse(
        content={
            "clis": statuses,
            "can_manage": True,
            "auto_install": os.environ.get(
                "KOOKAI_AUTO_INSTALL_CLIS",
                "1",
            ).lower()
            in {"1", "true", "yes", "on"},
        }
    )


@app.get("/api/local/status")
async def get_local_connection_status(request: Request):
    verify_cli_admin(request)
    reload_local_env_if_changed()
    try:
        return {"url": local_llm_base_url()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/local/connect")
async def connect_local_llm(request: Request):
    verify_cli_admin(request)
    reload_local_env_if_changed()
    try:
        raw_body = await request.body()
        if raw_body.strip():
            try:
                body = json.loads(raw_body)
            except (ValueError, UnicodeDecodeError) as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="Invalid JSON request body")
            if "url" in body and body["url"] is not None:
                raw_url = body["url"]
                if not isinstance(raw_url, str):
                    raise HTTPException(status_code=400, detail="Local LLM URL must be a string")
                if raw_url.strip():
                    normalized = normalize_local_base_url(raw_url)
                    _persist_local_env_var("KOOKAI_LOCAL_LLM_URL", normalized)
        resolve_claude_executable.cache_clear()
        resolve_qwen_executable.cache_clear()
        resolve_dsh_executable.cache_clear()
        url = local_llm_base_url()
        # Bypass discovery's cache so a newly started model appears immediately.
        # Aggregate both local endpoints (primary inference server + DGX 1214
        # via SSH tunnel) for the status cards and the runtime catalog.
        primary_models = await asyncio.to_thread(discover_local_models, force=True)
        models = list(primary_models or ())
        dgx_models = await asyncio.to_thread(
            discover_dgx1214_models, force=True, wait_seconds=2.0
        )
        models.extend(dgx_models or ())
        veltraqwen4_models = await asyncio.to_thread(
            discover_veltraqwen4_models, force=True
        )
        models.extend(veltraqwen4_models or ())
        occ4b_models = await asyncio.to_thread(
            discover_occ4b_models, force=True
        )
        models.extend(occ4b_models or ())
        catalog = await asyncio.to_thread(load_runtime_model_catalog)
    except (ValueError, ModelCatalogError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    mode = local_harness_mode()
    if mode == "claude":
        harness_info = {
            "id": "claude",
            "name": "Claude Code",
            "enabled": should_use_claude_local_harness(),
            "mode": mode,
            "installed": is_claude_available(),
        }
    elif mode == "dsh":
        harness_info = {
            "id": "dsh",
            "name": "DeepSeek Harness",
            "enabled": should_use_dsh_harness(),
            "mode": mode,
            "installed": is_dsh_available(),
        }
    else:
        harness_info = {
            "id": "qwen",
            "name": "Qwen Code",
            "enabled": should_use_qwen_harness(),
            "mode": mode,
            "installed": is_qwen_available(),
        }
    return {
        "url": url,
        "status": "ready" if models else "no_models",
        "models": [{"id": model["id"], "label": model["label"]} for model in models],
        "catalog": public_model_catalog(catalog),
        "harness": harness_info,
    }


class SettingsUpdate(BaseModel):
    groq_api_key: str | None = None
    openai_api_key: str | None = None
    meta_api_key: str | None = None


@app.get("/api/settings")
async def get_settings():
    from video_processor import load_all_whisper_keys, parse_key_candidates

    groq_keys = [k for b, k in load_all_whisper_keys("groq")]
    openai_keys = [k for b, k in load_all_whisper_keys("openai")]
    meta_key = os.environ.get("META_API_KEY", "") or os.environ.get("MUSE_API_KEY", "")
    
    def mask_key(k: str) -> str:
        if not k:
            return ""
        if len(k) <= 8:
            return "*****"
        return k[:6] + "..." + k[-4:]

    masked_groq = ", ".join([mask_key(k) for k in groq_keys])
    masked_openai = ", ".join([mask_key(k) for k in openai_keys])
    masked_meta = mask_key(meta_key)

    return {
        "groq_api_key_masked": masked_groq,
        "has_groq_key": len(groq_keys) > 0,
        "groq_key_count": len(groq_keys),
        "openai_api_key_masked": masked_openai,
        "has_openai_key": len(openai_keys) > 0,
        "openai_key_count": len(openai_keys),
        "meta_api_key_masked": masked_meta,
        "has_meta_key": bool(meta_key),
    }


@app.post("/api/settings")
async def update_settings(payload: SettingsUpdate):
    env_path = Path(APP_DIR) / ".env"
    env_vars = {}
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    env_vars[k.strip()] = v.strip()
        except Exception:
            pass

    if payload.groq_api_key is not None:
        groq_val = payload.groq_api_key.strip()
        env_vars["GROQ_API_KEY"] = groq_val
        os.environ["GROQ_API_KEY"] = groq_val

    if payload.openai_api_key is not None:
        openai_val = payload.openai_api_key.strip()
        env_vars["OPENAI_API_KEY"] = openai_val
        os.environ["OPENAI_API_KEY"] = openai_val

    if payload.meta_api_key is not None:
        meta_val = payload.meta_api_key.strip()
        env_vars["META_API_KEY"] = meta_val
        env_vars["MUSE_API_KEY"] = meta_val
        os.environ["META_API_KEY"] = meta_val
        os.environ["MUSE_API_KEY"] = meta_val

    lines = [f"{k}={v}" for k, v in env_vars.items()]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"status": "ok", "message": "Settings updated successfully"}


@app.post("/api/cli/{cli_id}/install")
async def install_cli_requirement(cli_id: str, request: Request):
    verify_cli_admin(request)
    if cli_id not in {"agy", "claude", "codex", "kimi", "grok", "muse", "deepseek", "zai", "qwen", "dsh"}:
        raise HTTPException(status_code=404, detail="Unknown CLI")
    status = await asyncio.to_thread(install_cli, cli_id)
    resolve_codex_executable.cache_clear()
    resolve_claude_executable.cache_clear()
    resolve_kimi_executable.cache_clear()
    resolve_grok_executable.cache_clear()
    resolve_muse_executable.cache_clear()
    resolve_deepseek_executable.cache_clear()
    resolve_zai_executable.cache_clear()
    resolve_qwen_executable.cache_clear()
    resolve_dsh_executable.cache_clear()
    return JSONResponse(
        status_code=200 if status["installed"] else 500,
        content={"cli": status},
    )


@app.post("/api/cli/{cli_id}/connect")
async def connect_cli_account(cli_id: str, request: Request):
    verify_cli_admin(request)
    if cli_id not in {"agy", "claude", "codex", "kimi", "grok", "muse", "deepseek", "zai", "qwen", "dsh"}:
        raise HTTPException(status_code=404, detail="Unknown CLI")

    statuses = {
        status["id"]: status
        for status in await asyncio.to_thread(
            get_cli_statuses,
            os.path.join(APP_DIR, "requirements.txt"),
        )
    }
    status = statuses.get(cli_id)
    if not status or not status["installed"]:
        raise HTTPException(
            status_code=409,
            detail=f"{cli_id} is not installed. Install it before connecting.",
        )

    result = await asyncio.to_thread(
        launch_cli_login,
        cli_id,
        APP_DIR,
    )
    return JSONResponse(
        status_code=200 if result["launched"] else 503,
        content=result,
    )


class CreateProfileRequest(BaseModel):
    cli_id: str
    label: str
    profile_id: Optional[str] = None


@app.get("/api/harness/profiles")
async def get_harness_profiles(request: Request, cli_id: Optional[str] = None):
    verify_authorization(request)
    return JSONResponse(content={"profiles": list_profiles(cli_id=cli_id)})


@app.post("/api/harness/profiles")
async def create_harness_profile_endpoint(request: CreateProfileRequest, req_raw: Request):
    verify_cli_admin(req_raw)
    try:
        record = create_profile(
            cli_id=request.cli_id,
            label=request.label,
            profile_id=request.profile_id,
        )
        return JSONResponse(status_code=201, content=record)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/harness/profiles/{profile_id}")
async def delete_harness_profile_endpoint(profile_id: str, req_raw: Request):
    verify_cli_admin(req_raw)
    try:
        ok = delete_profile(profile_id, delete_files=True)
        if not ok:
            raise HTTPException(status_code=404, detail="Profile not found")
        return JSONResponse(content={"success": True, "deleted": profile_id})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/harness/profiles/{profile_id}/default")
async def set_default_harness_profile_endpoint(profile_id: str, req_raw: Request):
    verify_cli_admin(req_raw)
    prof = get_profile(profile_id)
    if not prof:
        raise HTTPException(status_code=404, detail="Profile not found")
    ok = set_default_profile(prof["cli_id"], profile_id)
    return JSONResponse(content={"success": ok, "default_profile": profile_id})


@app.post("/api/harness/profiles/{profile_id}/connect")
async def connect_harness_profile_endpoint(profile_id: str, req_raw: Request):
    verify_cli_admin(req_raw)
    prof = get_profile(profile_id)
    if not prof:
        raise HTTPException(status_code=404, detail="Profile not found")
    cli_id = prof["cli_id"]
    statuses = {
        status["id"]: status
        for status in await asyncio.to_thread(
            get_cli_statuses,
            os.path.join(APP_DIR, "requirements.txt"),
        )
    }
    status = statuses.get(cli_id)
    if not status or not status["installed"]:
        raise HTTPException(
            status_code=409,
            detail=f"{cli_id} is not installed. Install it before connecting.",
        )
    scoped_env = get_profile_scoped_env(profile_id)
    result = await asyncio.to_thread(
        launch_cli_login,
        cli_id,
        APP_DIR,
        env_override=scoped_env,
    )
    return JSONResponse(
        status_code=200 if result["launched"] else 503,
        content=result,
    )


@app.get("/api/models")
async def get_models(
    request: Request,
    include_disabled: bool = False,
    include_local: bool = False,
    wait_for_sync: bool = True,
):
    verify_authorization(request)
    if include_disabled and not can_manage_cli_connections(request):
        raise HTTPException(
            status_code=403,
            detail="Local access is required to view disabled models",
        )

    # Installed mobile clients already GET this endpoint on launch. Wait for
    # fresh discovery instead of returning the old list before it completes.
    # Keep startup bounded, and let the shared worker finish after a timeout.
    sync_status = "cached"
    try:
        task = model_catalog_sync_task()
        if task is not None:
            if wait_for_sync:
                await asyncio.wait_for(asyncio.shield(task), timeout=MODEL_CATALOG_WAIT_SECONDS)
                sync_status = "complete"
            else:
                sync_status = "pending"
    except asyncio.TimeoutError:
        sync_status = "pending"
    except Exception:
        sync_status = "failed"

    skip_token = _skip_local_discovery_var.set(not include_local)
    try:
        catalog = await asyncio.to_thread(load_runtime_model_catalog)
    except ModelCatalogError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _skip_local_discovery_var.reset(skip_token)
    # Older clients reject an unknown provider for the entire catalog.
    if not include_local:
        catalog["models"] = [m for m in catalog["models"] if m["provider"] != "local"]
    return JSONResponse(
        headers={"Cache-Control": "no-store", "X-KookAI-Model-Sync": sync_status},
        content=public_model_catalog(
            catalog,
            include_disabled=include_disabled,
        )
    )


@app.post("/api/models/sync")
async def sync_models_endpoint(request: Request):
    verify_authorization(request)
    try:
        catalog, updated = await asyncio.shield(model_catalog_sync_task(force=True))
        return JSONResponse(
            content={
                "status": "success",
                "updated": updated,
                "catalog_version": catalog["catalog_version"],
                "model_count": len(catalog["models"]),
            }
        )
    except Exception as exc:
        logging.error("Failed to sync model catalog: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/api/models")
async def update_models(request: Request):
    verify_cli_admin(request)
    try:
        payload = await request.json()
        catalog = save_model_catalog(MODEL_CATALOG_PATH, payload)
        configure_codex_catalog(catalog["models"])
        configure_claude_catalog(catalog["models"])
        configure_kimi_catalog(catalog["models"])
        configure_grok_catalog(catalog["models"])
        configure_muse_catalog(catalog["models"])
        configure_deepseek_catalog(catalog["models"])
        configure_zai_catalog(catalog["models"])
    except (ModelCatalogError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        content={
            "status": "success",
            **public_model_catalog(catalog, include_disabled=True),
        }
    )


class ChatRequest(BaseModel):
    message: str
    model: str
    workspace: str
    target: str
    conversation_id: str
    provider: Optional[str] = None
    effort: Optional[str] = "Medium"
    speed: Optional[str] = "Standard"
    thinking: Optional[bool] = None
    profile_id: Optional[str] = None


def resolve_chat_model(request: ChatRequest) -> dict:
    catalog = load_runtime_model_catalog()
    model = resolve_catalog_model(catalog, request.model)
    if not model:
        raise ValueError(
            f"Unknown or disabled model: {request.model}. Refresh the model catalog."
        )
    requested_provider = (request.provider or "").strip().lower()
    if requested_provider and requested_provider != model["provider"]:
        if not (requested_provider == "agy" and model["provider"] == "claude"):
            raise ValueError(
                f"Model {model['id']} must use the {model['provider']} provider"
            )
    return model


def verify_chat_model_request(request: ChatRequest) -> None:
    try:
        resolve_chat_model(request)
    except (ModelCatalogError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

# Temp UUID to actual conversation ID mapping
convo_id_mapping = {}
convo_id_mapping_lock = threading.RLock()
local_affinity_keys: dict[str, str] = {}


def _resolve_local_affinity_key(*candidate_ids: Optional[str]) -> str:
    with convo_id_mapping_lock:
        for cid in candidate_ids:
            clean = str(cid or "").strip()
            if clean and clean in local_affinity_keys:
                return local_affinity_keys[clean]
        for cid in candidate_ids:
            clean = str(cid or "").strip()
            if clean:
                local_affinity_keys[clean] = clean
                return clean
    return ""


def _bind_local_affinity_key(new_cid: Optional[str], affinity_key: str) -> None:
    clean_new = str(new_cid or "").strip()
    clean_key = str(affinity_key or "").strip()
    if not clean_new or not clean_key:
        return
    with convo_id_mapping_lock:
        if len(local_affinity_keys) > 4096:
            local_affinity_keys.clear()
        local_affinity_keys[clean_new] = clean_key

# In-memory session message cache (stores active tab sessions)
in_memory_chats = {}
in_memory_chats_lock = threading.RLock()

# Persistent metadata/history for conversations started through each CLI.
#
# The canonical store is also used for agy conversations. Recent agy CLI
# versions do not always create a transcript/database artifact that KookAI can
# rediscover after the server restarts, so relying on those artifacts alone can
# make a completed conversation disappear from the sidebar.
CANONICAL_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "conversations.json")
canonical_conversations_lock = threading.Lock()
CODEX_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "codex_conversations.json")
codex_conversations_lock = threading.Lock()
CLAUDE_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "claude_conversations.json")
claude_conversations_lock = threading.Lock()
KIMI_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "kimi_conversations.json")
kimi_conversations_lock = threading.Lock()
GROK_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "grok_conversations.json")
grok_conversations_lock = threading.Lock()
CONVERSATION_METADATA_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "conversation_metadata.json")
conversation_metadata_lock = threading.Lock()


def _load_canonical_conversation_records() -> dict:
    if not os.path.exists(CANONICAL_CONVERSATIONS_FILE):
        return {}
    try:
        with open(CANONICAL_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load canonical conversation history: {e}")
        return {}


def _save_canonical_conversation_records(records: dict):
    os.makedirs(os.path.dirname(CANONICAL_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{CANONICAL_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, CANONICAL_CONVERSATIONS_FILE)


def _build_persisted_message_entry(
    role: str, content: str, metrics: Optional[dict] = None
) -> dict:
    entry: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant":
        norm_metrics = normalize_response_metrics(metrics)
        if norm_metrics:
            entry["metrics"] = norm_metrics
    return entry


def persist_canonical_conversation(
    conversation_id: str,
    project: str,
    model: str,
    provider: str,
    messages: List[dict],
    effort: Optional[str] = None,
    speed: Optional[str] = None,
    thinking: Optional[bool] = None,
):
    """Persist a complete provider-agnostic transcript atomically."""
    if not conversation_id:
        return

    normalized_messages = [
        _build_persisted_message_entry(
            message.get("role"),
            message.get("content", ""),
            message.get("metrics"),
        )
        for message in messages
        if isinstance(message, dict) and message.get("role") in {"user", "assistant"}
    ]
    if not normalized_messages:
        return

    now = datetime.datetime.now().timestamp()
    first_user_message = next(
        (
            message["content"]
            for message in normalized_messages
            if message["role"] == "user" and message["content"]
        ),
        "",
    )
    clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", first_user_message).strip()
    if not clean_title:
        clean_title = "Conversation"
    if len(clean_title) > 40:
        clean_title = clean_title[:40] + "..."

    with canonical_conversations_lock:
        records = _load_canonical_conversation_records()
        existing = records.get(conversation_id, {})
        records[conversation_id] = {
            "id": conversation_id,
            "title": existing.get("title") or clean_title,
            "project": project or existing.get("project", "agy"),
            "provider": provider or existing.get("provider", "agy"),
            "model": model or existing.get("model"),
            "effort": effort if effort is not None else existing.get("effort"),
            "speed": speed if speed is not None else existing.get("speed"),
            "thinking": thinking if thinking is not None else existing.get("thinking"),
            "timestamp": now,
            "messages": normalized_messages,
        }
        _save_canonical_conversation_records(records)


def get_canonical_conversations() -> List[dict]:
    with canonical_conversations_lock:
        records = _load_canonical_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_canonical_conversation(conversation_id: str) -> Optional[dict]:
    with canonical_conversations_lock:
        record = _load_canonical_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


def merge_conversation_sources(*sources: List[dict]) -> List[dict]:
    """Merge conversation lists while preserving first-source precedence."""
    merged = []
    seen_ids = set()
    for source in sources:
        for conversation in source:
            conversation_id = conversation.get("id")
            if not conversation_id or conversation_id in seen_ids:
                continue
            seen_ids.add(conversation_id)
            merged.append(conversation)
    return merged


def _load_conversation_metadata() -> dict:
    if not os.path.exists(CONVERSATION_METADATA_FILE):
        return {}
    try:
        with open(CONVERSATION_METADATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load conversation metadata: {e}")
        return {}

def _save_conversation_metadata(records: dict):
    os.makedirs(os.path.dirname(CONVERSATION_METADATA_FILE), exist_ok=True)
    temp_path = f"{CONVERSATION_METADATA_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, CONVERSATION_METADATA_FILE)

def persist_conversation_metadata(
    conversation_id: str,
    project: str,
    model: str,
    provider: str,
    effort: Optional[str] = None,
    speed: Optional[str] = None,
    thinking: Optional[bool] = None,
):
    if not conversation_id:
        return
    now = datetime.datetime.now().timestamp()
    with conversation_metadata_lock:
        records = _load_conversation_metadata()
        existing = records.get(conversation_id, {})
        records[conversation_id] = {
            "id": conversation_id,
            "project": project or existing.get("project"),
            "model": model or existing.get("model"),
            "provider": provider or existing.get("provider", "agy"),
            "effort": effort if effort is not None else existing.get("effort"),
            "speed": speed if speed is not None else existing.get("speed"),
            "thinking": thinking if thinking is not None else existing.get("thinking"),
            "timestamp": now,
        }
        _save_conversation_metadata(records)


class AgentCommandCancelled(Exception):
    """Raised when an agent command execution is cancelled by the user."""
    pass


class CancelTaskRequest(BaseModel):
    task_id: Optional[str] = None
    conversation_id: Optional[str] = None
    workspace: Optional[str] = None
    batch_id: Optional[str] = None


class BatchChatTaskRequest(BaseModel):
    message: str
    model: str
    workspaces: List[str]
    target: str = "Sandbox"
    provider: Optional[str] = None
    effort: Optional[str] = "Medium"
    speed: Optional[str] = "Standard"
    thinking: Optional[bool] = None
    profile_id: Optional[str] = None
    conversation_ids: Optional[dict[str, str]] = None


MAX_CONCURRENT_CHAT_TASKS = max(
    1, int(os.environ.get("KOOKAI_MAX_CONCURRENT_TASKS", "8"))
)
chat_task_semaphore = threading.Semaphore(MAX_CONCURRENT_CHAT_TASKS)

# Background chat task state for polling progress while agy is still running.
chat_tasks = {}
chat_tasks_lock = threading.Lock()
chat_task_cancel_events: dict[str, threading.Event] = {}
chat_task_active_procs: dict[str, tuple[subprocess.Popen, Optional[int]]] = {}
chat_task_active_procs_lock = threading.Lock()
current_task_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_task_id_var", default=None
)
current_turn_metrics_var: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "current_turn_metrics_var", default=None
)


def clear_turn_metrics() -> None:
    current_turn_metrics_var.set(None)


def record_turn_metrics(metrics: Optional[dict]) -> None:
    current_turn_metrics_var.set(normalize_response_metrics(metrics))


def get_recorded_turn_metrics() -> Optional[dict]:
    return normalize_response_metrics(current_turn_metrics_var.get())


def _build_cli_turn_metrics(
    usage: Any,
    wall_duration_s: float,
    *,
    llm_duration_s: Optional[float] = None,
) -> Optional[dict]:
    if not isinstance(usage, dict):
        return None
    in_tok, out_tok = extract_usage_token_counts(usage)
    if out_tok is None:
        return None
    api_ms = usage.get("duration_api_ms")
    total_ms = usage.get("duration_ms")
    eff_gen_s = llm_duration_s
    if eff_gen_s is None or eff_gen_s <= 0:
        if isinstance(api_ms, (int, float)) and not isinstance(api_ms, bool) and api_ms > 0:
            eff_gen_s = float(api_ms) / 1000.0
        elif isinstance(total_ms, (int, float)) and not isinstance(total_ms, bool) and total_ms > 0:
            eff_gen_s = float(total_ms) / 1000.0
        else:
            eff_gen_s = wall_duration_s
    eff_total_s = (
        float(total_ms) / 1000.0
        if isinstance(total_ms, (int, float)) and not isinstance(total_ms, bool) and total_ms > 0
        else wall_duration_s
    )
    return build_response_metrics(
        output_tokens=out_tok,
        duration_s=eff_gen_s,
        input_tokens=in_tok,
        total_duration_s=eff_total_s,
    )


def _parse_iso_utc_epoch(value: Any) -> Optional[float]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _extract_latest_agy_turn_metrics(
    cid: str,
    min_wall_time: float,
    wall_duration_s: float,
) -> Optional[dict]:
    """Read real PLANNER_RESPONSE token counts from an agy conversation transcript."""
    if not cid or os.path.basename(cid) != cid or ".." in cid or "/" in cid or "\\" in cid:
        return None
    transcript_path = None
    for base_dir in ALL_ANTIGRAVITY_CLI_DIRS:
        folder = os.path.join(base_dir, "brain", cid)
        if os.path.isdir(folder):
            transcript_path = _resolve_transcript_path(folder)
            if transcript_path:
                break
    if not transcript_path or not os.path.isfile(transcript_path):
        return None

    steps: list[dict] = []
    try:
        with open(transcript_path, "r", encoding="utf-8", errors="ignore") as tf:
            for raw_line in tf:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    steps.append(obj)
    except OSError:
        return None

    last_user_idx = -1
    for idx in range(len(steps) - 1, -1, -1):
        if steps[idx].get("type") == "USER_INPUT":
            last_user_idx = idx
            break
    if last_user_idx < 0:
        return None

    user_ts = _parse_iso_utc_epoch(steps[last_user_idx].get("created_at"))
    if user_ts is not None and min_wall_time > 0 and user_ts < (min_wall_time - 15.0):
        return None

    total_out = 0
    total_in = 0
    saw_in = False
    tool_wait_s = 0.0
    last_planner_ts: Optional[float] = None
    in_tool_batch = False
    last_tool_ts: Optional[float] = None

    for step in steps[last_user_idx + 1 :]:
        stype = step.get("type")
        step_ts = _parse_iso_utc_epoch(step.get("created_at"))
        if stype == "PLANNER_RESPONSE":
            if in_tool_batch and last_planner_ts is not None and last_tool_ts is not None:
                if last_tool_ts > last_planner_ts:
                    tool_wait_s += last_tool_ts - last_planner_ts
            in_tool_batch = False
            last_tool_ts = None
            last_planner_ts = step_ts
            in_tok, out_tok = extract_usage_token_counts(step)
            if out_tok is not None:
                total_out += out_tok
            if in_tok is not None:
                total_in += in_tok
                saw_in = True
        elif stype == "GENERIC":
            in_tool_batch = True
            if step_ts is not None:
                last_tool_ts = step_ts

    if total_out <= 0:
        return None

    llm_dur_s = wall_duration_s
    if 0.0 < tool_wait_s < (wall_duration_s - 0.1):
        llm_dur_s = wall_duration_s - tool_wait_s

    return build_response_metrics(
        output_tokens=total_out,
        duration_s=llm_dur_s,
        input_tokens=total_in if saw_in else None,
        total_duration_s=wall_duration_s,
    )
_claimed_agy_cids: set[str] = set()
_claimed_agy_cids_lock = threading.Lock()

# Multi-step interview logic for /grill-me
interview_states = {} # conversation_id -> current_question_index
interview_states_lock = threading.RLock()

# Pending media uploads for the next message (actual_cid -> list of absolute file paths)
pending_media = {}
pending_media_lock = threading.RLock()

DEFAULT_INTERVIEW_QUESTIONS = [
    {
        "type": "question",
        "question": "Should we add a manual Light/Dark mode toggle switch to the web app, or should it continue to strictly follow your macOS system settings?",
        "options": [
            "(Recommended) Add a manual Light/Dark mode toggle switch in the UI (e.g. next to Settings or Header) for full user control.",
            "Keep the current behavior where the theme strictly follows the macOS system settings."
        ],
        "allow_other": True
    },
    {
        "type": "question",
        "question": "What type of transition animations would you prefer when navigation panels are switched or loaded?",
        "options": [
            "(Recommended) Smooth, premium slide-and-fade animations.",
            "Instant switching (no animations) for maximum speed and simplicity."
        ],
        "allow_other": True
    },
    {
        "type": "question",
        "question": "How would you like the sidebar list to organize nested conversations under each project?",
        "options": [
            "(Recommended) Display only the 5 most recent conversations, with a \"See all\" button.",
            "Show all conversations in a single scrollable list under each project folder."
        ],
        "allow_other": True
    }
]

def get_workspace_alignment_context(cwd_path: str) -> str:
    """Read alignment_preferences.json or workspace rules and return formatted system prompt instructions."""
    try:
        if (
            not cwd_path
            or len(cwd_path.encode("utf-8")) > 4096
            or any(len(part.encode("utf-8")) > 255 for part in cwd_path.replace("\\", "/").split("/"))
            or not os.path.exists(cwd_path)
        ):
            return ""
    except (OSError, ValueError):
        return ""
    
    pref_file = os.path.join(cwd_path, "alignment_preferences.json")
    pref_md_file = os.path.join(cwd_path, "alignment_preferences.md")
    agents_file = os.path.join(cwd_path, ".agents", "AGENTS.md")
    root_agents_file = os.path.join(cwd_path, "AGENTS.md")
    
    summary_text = ""
    if os.path.exists(pref_file):
        try:
            with open(pref_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content.startswith("{"):
                    data = json.loads(content)
                    if isinstance(data, dict):
                        summary_text = data.get("summary", "")
                        if not summary_text and "answers" in data:
                            lines = []
                            for a in data["answers"]:
                                lines.append(f"- Step {a.get('step', '?')}: {a.get('answer', '')}")
                            summary_text = "\n".join(lines)
                else:
                    summary_text = content
        except Exception:
            pass

    if not summary_text and os.path.exists(pref_md_file):
        try:
            with open(pref_md_file, "r", encoding="utf-8") as f:
                summary_text = f.read().strip()
        except Exception:
            pass

    if not summary_text and os.path.exists(agents_file):
        try:
            with open(agents_file, "r", encoding="utf-8") as f:
                summary_text = f.read().strip()
        except Exception:
            pass

    if not summary_text and os.path.exists(root_agents_file):
        try:
            with open(root_agents_file, "r", encoding="utf-8") as f:
                summary_text = f.read().strip()
        except Exception:
            pass

    if summary_text:
        return f"\n\n[WORKSPACE DESIGN ALIGNMENT & PREFERENCES IN EFFECT]\n{summary_text}\n"
    return ""


# Mock seed conversations to match user screenshot layout on startup
SEED_CONVERSATIONS = [
    {
        "id": "mock-vo-1",
        "title": "การใช้งาน Obsidian ร่วมกับโปรเจกต์",
        "project": "VirtualOffice",
        "timestamp": 1782631546.0,
        "messages": [
            {"role": "user", "content": "ขอตัวอย่างการใช้งาน Obsidian ในโปรเจกต์นี้หน่อย"},
            {"role": "assistant", "content": "การใช้งาน Obsidian ร่วมกับโปรเจกต์มีขั้นตอนดังนี้ครับ:\n\n1. **ติดตั้ง Obsidian** และเปิดโฟลเดอร์คู่มือ\n2. **ใช้หน้าเทมเพลต** สำหรับบันทึกความคืบหน้างาน\n3. **สร้างลิงก์เชื่อมโยง** ไปยังไฟล์โครงสร้างในโครงการเพื่อความสะดวกรวดเร็ว"}
        ]
    },
    {
        "id": "mock-vo-2",
        "title": "Fixing Camera Zoom Bug",
        "project": "VirtualOffice",
        "timestamp": 1782631536.0,
        "messages": [
            {"role": "user", "content": "Camera zoom is bugged on Android device."},
            {"role": "assistant", "content": "Let's inspect the camera controller to fix the zoom bounds on Android."}
        ]
    },
    {
        "id": "mock-vo-3",
        "title": "### เปรียบเทียบแนวทางลดต้นทุน AI Agent",
        "project": "VirtualOffice",
        "timestamp": 1782631526.0,
        "messages": [
            {"role": "user", "content": "เปรียบเทียบแนวทางประหยัดงบสำหรับรัน AI Agent"},
            {"role": "assistant", "content": "แนวทางการลดต้นทุนรัน AI Agent:\n- **Caching**: เก็บผลการเรียกซ้ำ\n- **Model Routing**: เลือกใช้โมเดลเล็กสำหรับงานง่าย\n- **Token Truncation**: ควบคุมประวัติแชท"}
        ]
    },
    {
        "id": "mock-vo-4",
        "title": "Analyzing Risk Agent DeepSeek Requests",
        "project": "VirtualOffice",
        "timestamp": 1782631516.0,
        "messages": [
            {"role": "user", "content": "Analyze risk parameters for DeepSeek API requests"},
            {"role": "assistant", "content": "Analysis of DeepSeek API usage shows no token leaks. Recommended rate limits are set."}
        ]
    },
    {
        "id": "mock-vo-5",
        "title": "Rebacktesting Failed Strategies",
        "project": "VirtualOffice",
        "timestamp": 1782631506.0,
        "messages": []
    },
    {
        "id": "mock-vo-6",
        "title": "กด connect แล้วก็เงียบไปเลย",
        "project": "VirtualOffice",
        "timestamp": 1782631496.0,
        "messages": []
    },
    {
        "id": "mock-vo-7",
        "title": "Debugging Production Remote Desktop",
        "project": "VirtualOffice",
        "timestamp": 1782631486.0,
        "messages": []
    }
]


def _load_codex_conversation_records() -> dict:
    if not os.path.exists(CODEX_CONVERSATIONS_FILE):
        return {}
    try:
        with open(CODEX_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load Codex conversation history: {e}")
        return {}


def _save_codex_conversation_records(records: dict):
    os.makedirs(os.path.dirname(CODEX_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{CODEX_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, CODEX_CONVERSATIONS_FILE)


def persist_codex_exchange(
    conversation_id: str,
    project: str,
    model: str,
    effort: str,
    speed: str,
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
):
    if not conversation_id.startswith(CODEX_CONVERSATION_PREFIX):
        return

    now = datetime.datetime.now().timestamp()
    with codex_conversations_lock:
        records = _load_codex_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])

        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "Codex conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."

        records[conversation_id] = {
            "id": conversation_id,
            "session_id": codex_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "codex",
            "model": model,
            "effort": effort,
            "speed": speed,
            "timestamp": now,
            "messages": messages,
        }
        _save_codex_conversation_records(records)


def get_codex_conversations() -> List[dict]:
    with codex_conversations_lock:
        records = _load_codex_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_codex_conversation(conversation_id: str) -> Optional[dict]:
    with codex_conversations_lock:
        record = _load_codex_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


def _load_claude_conversation_records() -> dict:
    if not os.path.exists(CLAUDE_CONVERSATIONS_FILE):
        return {}
    try:
        with open(CLAUDE_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load Claude conversation history: {e}")
        return {}


def _save_claude_conversation_records(records: dict):
    os.makedirs(os.path.dirname(CLAUDE_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{CLAUDE_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, CLAUDE_CONVERSATIONS_FILE)


def persist_claude_exchange(
    conversation_id: str,
    project: str,
    model: str,
    effort: str,
    thinking: bool,
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
):
    if not conversation_id.startswith(CLAUDE_CONVERSATION_PREFIX):
        return

    now = datetime.datetime.now().timestamp()
    with claude_conversations_lock:
        records = _load_claude_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])

        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "Claude conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."

        records[conversation_id] = {
            "id": conversation_id,
            "session_id": claude_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "claude",
            "model": model,
            "effort": effort,
            "thinking": thinking,
            "timestamp": now,
            "messages": messages,
        }
        _save_claude_conversation_records(records)


def get_claude_conversations() -> List[dict]:
    with claude_conversations_lock:
        records = _load_claude_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_claude_conversation(conversation_id: str) -> Optional[dict]:
    with claude_conversations_lock:
        record = _load_claude_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


def _load_kimi_conversation_records() -> dict:
    if not os.path.exists(KIMI_CONVERSATIONS_FILE):
        return {}
    try:
        with open(KIMI_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load Kimi conversation history: {e}")
        return {}


def _save_kimi_conversation_records(records: dict):
    os.makedirs(os.path.dirname(KIMI_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{KIMI_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, KIMI_CONVERSATIONS_FILE)


def persist_kimi_exchange(
    conversation_id: str,
    project: str,
    model: str,
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
):
    if not conversation_id.startswith(KIMI_CONVERSATION_PREFIX):
        return

    now = datetime.datetime.now().timestamp()
    with kimi_conversations_lock:
        records = _load_kimi_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])

        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "Kimi conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."

        records[conversation_id] = {
            "id": conversation_id,
            "session_id": kimi_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "kimi",
            "model": model,
            "thinking": True,
            "timestamp": now,
            "messages": messages,
        }
        _save_kimi_conversation_records(records)


def get_kimi_conversations() -> List[dict]:
    with kimi_conversations_lock:
        records = _load_kimi_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_kimi_conversation(conversation_id: str) -> Optional[dict]:
    with kimi_conversations_lock:
        record = _load_kimi_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


def _load_grok_conversation_records() -> dict:
    if not os.path.exists(GROK_CONVERSATIONS_FILE):
        return {}
    try:
        with open(GROK_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load Grok conversation history: {e}")
        return {}


def _save_grok_conversation_records(records: dict):
    os.makedirs(os.path.dirname(GROK_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{GROK_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, GROK_CONVERSATIONS_FILE)


def persist_grok_exchange(
    conversation_id: str,
    project: str,
    model: str,
    effort: Optional[str],
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
):
    if not conversation_id.startswith(GROK_CONVERSATION_PREFIX):
        return

    now = datetime.datetime.now().timestamp()
    with grok_conversations_lock:
        records = _load_grok_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])

        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "Grok conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."

        records[conversation_id] = {
            "id": conversation_id,
            "session_id": grok_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "xai",
            "model": model,
            "effort": effort,
            "timestamp": now,
            "messages": messages,
        }
        _save_grok_conversation_records(records)


def get_grok_conversations() -> List[dict]:
    with grok_conversations_lock:
        records = _load_grok_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_grok_conversation(conversation_id: str) -> Optional[dict]:
    with grok_conversations_lock:
        record = _load_grok_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


MUSE_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "muse_conversations.json")
muse_conversations_lock = threading.Lock()


def _load_muse_conversation_records() -> dict:
    if not os.path.exists(MUSE_CONVERSATIONS_FILE):
        return {}
    try:
        with open(MUSE_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load Muse conversation history: {e}")
        return {}


def _save_muse_conversation_records(records: dict):
    os.makedirs(os.path.dirname(MUSE_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{MUSE_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, MUSE_CONVERSATIONS_FILE)


def persist_muse_exchange(
    conversation_id: str,
    project: str,
    model: str,
    effort: Optional[str],
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
):
    if not conversation_id.startswith(MUSE_CONVERSATION_PREFIX):
        return

    now = datetime.datetime.now().timestamp()
    with muse_conversations_lock:
        records = _load_muse_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])

        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "Muse conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."

        records[conversation_id] = {
            "id": conversation_id,
            "session_id": muse_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "muse",
            "model": model,
            "effort": effort,
            "timestamp": now,
            "messages": messages,
        }
        _save_muse_conversation_records(records)


def get_muse_conversations() -> List[dict]:
    with muse_conversations_lock:
        records = _load_muse_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_muse_conversation(conversation_id: str) -> Optional[dict]:
    with muse_conversations_lock:
        record = _load_muse_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


DEEPSEEK_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "deepseek_conversations.json")
deepseek_conversations_lock = threading.Lock()


def _load_deepseek_conversation_records() -> dict:
    if not os.path.exists(DEEPSEEK_CONVERSATIONS_FILE):
        return {}
    try:
        with open(DEEPSEEK_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logging.error(f"Failed to load DeepSeek conversation history: {e}")
        return {}


def _save_deepseek_conversation_records(records: dict):
    os.makedirs(os.path.dirname(DEEPSEEK_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{DEEPSEEK_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, DEEPSEEK_CONVERSATIONS_FILE)


def persist_deepseek_exchange(
    conversation_id: str,
    project: str,
    model: str,
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
):
    if not conversation_id.startswith(DEEPSEEK_CONVERSATION_PREFIX):
        return

    now = datetime.datetime.now().timestamp()
    with deepseek_conversations_lock:
        records = _load_deepseek_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])

        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "DeepSeek conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."

        records[conversation_id] = {
            "id": conversation_id,
            "session_id": deepseek_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "deepseek",
            "model": model,
            "timestamp": now,
            "messages": messages,
        }
        _save_deepseek_conversation_records(records)


def get_deepseek_conversations() -> List[dict]:
    with deepseek_conversations_lock:
        records = _load_deepseek_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_deepseek_conversation(conversation_id: str) -> Optional[dict]:
    with deepseek_conversations_lock:
        record = _load_deepseek_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


ZAI_CONVERSATIONS_FILE = os.path.join(ANTIGRAVITY_DATA_DIR, "zai_conversations.json")
zai_conversations_lock = threading.Lock()


def _load_zai_conversation_records() -> dict:
    if not os.path.exists(ZAI_CONVERSATIONS_FILE):
        return {}
    try:
        with open(ZAI_CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logging.error("Failed to load Z.ai conversation history: %s", exc)
        return {}


def _save_zai_conversation_records(records: dict) -> None:
    os.makedirs(os.path.dirname(ZAI_CONVERSATIONS_FILE), exist_ok=True)
    temp_path = f"{ZAI_CONVERSATIONS_FILE}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, ZAI_CONVERSATIONS_FILE)


def persist_zai_exchange(
    conversation_id: str,
    project: str,
    model: str,
    user_message: str,
    assistant_message: str,
    metrics: Optional[dict] = None,
) -> None:
    if not conversation_id.startswith(ZAI_CONVERSATION_PREFIX):
        return
    now = datetime.datetime.now().timestamp()
    with zai_conversations_lock:
        records = _load_zai_conversation_records()
        record = records.get(conversation_id, {})
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.extend([
            {"role": "user", "content": user_message},
            _build_persisted_message_entry("assistant", assistant_message, metrics),
        ])
        clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", user_message).strip()
        if not clean_title:
            clean_title = "Z.ai GLM conversation"
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."
        records[conversation_id] = {
            "id": conversation_id,
            "session_id": zai_session_id(conversation_id),
            "title": record.get("title") or clean_title,
            "project": project,
            "provider": "zai",
            "model": model,
            "timestamp": now,
            "messages": messages,
        }
        _save_zai_conversation_records(records)


def get_zai_conversations() -> List[dict]:
    with zai_conversations_lock:
        records = _load_zai_conversation_records()
    conversations = [value for value in records.values() if isinstance(value, dict)]
    conversations.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return conversations


def get_zai_conversation(conversation_id: str) -> Optional[dict]:
    with zai_conversations_lock:
        record = _load_zai_conversation_records().get(conversation_id)
    return record if isinstance(record, dict) else None


# Helper: Get all database file names (conversation IDs) in antigravity/kookai folders
def get_existing_db_ids() -> set[str]:
    ids = set()
    for base_dir in ALL_ANTIGRAVITY_CLI_DIRS:
        pattern = os.path.join(base_dir, "conversations/*.db")
        for f in glob.glob(pattern):
            ids.add(os.path.basename(f)[:-3])
    return ids

# Helper: Resolve display name for projects
def clean_project_name(path_name: str) -> str:
    if not isinstance(path_name, str):
        return "agy"
    if path_name == "GinRaiD":
        return "GinRaiDee"
    if len(path_name.encode("utf-8")) > 100 or "\n" in path_name or path_name.startswith("(Recommended)"):
        return "agy"
    return path_name


def sanitize_conversation_id(cid: str) -> str:
    if not isinstance(cid, str):
        return "default"
    cleaned = (
        cid.replace("\n", " ")
        .replace("\r", " ")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("..", "_")
        .replace("\x00", "")
        .strip()
    )
    encoded = cleaned.encode("utf-8")
    if len(encoded) >= 120:
        cleaned = encoded[:100].decode("utf-8", errors="ignore").strip()
    return cleaned or "default"



WINDOWS_RESERVED_PROJECT_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


# Keep user-supplied project identifiers well below per-component filesystem
# limits (typically 255 bytes on Linux). This prevents malformed client input
# from reaching a filesystem API as a path.
MAX_PROJECT_ID_BYTES = 200


def validate_project_identifier(project_id: str) -> str:
    if not isinstance(project_id, str):
        raise ValueError("Invalid project ID")

    project_id = clean_project_name(project_id)
    if not project_id or os.path.basename(project_id) != project_id:
        raise ValueError(f"Invalid project ID: {project_id!r}")
    if "\x00" in project_id:
        raise ValueError("Invalid project ID contains a null byte")
    if len(project_id.encode("utf-8")) > MAX_PROJECT_ID_BYTES:
        raise ValueError("Invalid project ID: value is too long")
    return project_id


def validate_new_project_name(project_name: str) -> str:
    name = project_name.strip()
    if not name:
        raise ValueError("Project name is required")
    if len(name) > 100:
        raise ValueError("Project name must be 100 characters or fewer")
    if name in {".", ".."} or name.startswith("."):
        raise ValueError("Project name cannot be hidden or use a relative path")
    if name.endswith((" ", ".")):
        raise ValueError("Project name cannot end with a space or period")
    if any(character in name for character in '<>:"/\\|?*'):
        raise ValueError("Project name contains unsupported characters")
    if any(ord(character) < 32 for character in name):
        raise ValueError("Project name contains unsupported control characters")
    if name.split(".", 1)[0].upper() in WINDOWS_RESERVED_PROJECT_NAMES:
        raise ValueError("Project name is reserved by the operating system")
    return name


def create_project_directory(project_name: str) -> tuple[str, str]:
    name = validate_new_project_name(project_name)
    if not PROJECTS_ROOTS:
        raise OSError("No project root is configured")

    project_root = PROJECTS_ROOTS[0]
    if not os.path.isdir(project_root):
        raise OSError(f"Configured project root does not exist: {project_root}")

    display_name = clean_project_name(name)
    existing_names = {project.casefold() for project in get_desktop_projects()}
    if display_name.casefold() in existing_names:
        raise FileExistsError(f"A project named {display_name!r} already exists")

    root_realpath = os.path.realpath(project_root)
    project_path = os.path.join(project_root, name)
    candidate_realpath = os.path.realpath(project_path)
    if os.path.commonpath([candidate_realpath, root_realpath]) != root_realpath:
        raise ValueError("Project path must stay inside the configured project root")

    try:
        os.mkdir(project_path)
    except FileExistsError as exc:
        raise FileExistsError(f"A project named {display_name!r} already exists") from exc

    return display_name, project_path


IGNORED_SYSTEM_DIRS = {
    "__pycache__", "node_modules", "venv", ".venv", "env", ".env",
    "build", "dist", ".data", ".agents", ".codex", ".git"
}


def _load_custom_projects() -> list[dict[str, str]]:
    with custom_projects_lock:
        if not CUSTOM_PROJECTS_FILE or not os.path.isfile(CUSTOM_PROJECTS_FILE):
            return []
        try:
            with open(CUSTOM_PROJECTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logging.warning(f"Failed to read custom projects file {CUSTOM_PROJECTS_FILE}: {e}")
            return []

    raw_items = data.get("projects") if isinstance(data, dict) else data
    if not isinstance(raw_items, list):
        return []

    valid: list[dict[str, str]] = []
    seen_names: set[str] = set()
    seen_realpaths: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("name")
        raw_path = item.get("path")
        if not isinstance(raw_name, str) or not isinstance(raw_path, str):
            continue
        name = raw_name.strip()
        path = os.path.abspath(os.path.expanduser(os.path.expandvars(raw_path.strip())))
        if not name or not path or not os.path.isdir(path):
            continue
        try:
            rp = os.path.normcase(os.path.realpath(path))
        except OSError:
            continue
        if name.casefold() in seen_names or rp in seen_realpaths:
            continue
        seen_names.add(name.casefold())
        seen_realpaths.add(rp)
        valid.append({"name": name, "path": path})
    return valid


def _save_custom_projects(entries: list[dict[str, str]]) -> None:
    with custom_projects_lock:
        parent = os.path.dirname(CUSTOM_PROJECTS_FILE)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{CUSTOM_PROJECTS_FILE}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump({"projects": entries}, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, CUSTOM_PROJECTS_FILE)


def _discover_root_project_entries() -> list[tuple[str, str]]:
    """Return list of (display_name, full_path) for directories inside PROJECTS_ROOTS."""
    found: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for project_root in PROJECTS_ROOTS:
        if not os.path.isdir(project_root):
            logging.warning(f"Configured project root does not exist: {project_root}")
            continue
        try:
            root_realpath = os.path.realpath(project_root)
            entries = sorted(os.listdir(project_root), key=str.casefold)
        except OSError as e:
            logging.error(f"Error scanning project root {project_root}: {e}")
            continue

        for entry in entries:
            try:
                full_path = os.path.join(project_root, entry)
                if (
                    os.path.isdir(full_path)
                    and not entry.startswith(".")
                    and entry not in IGNORED_SYSTEM_DIRS
                    and os.path.commonpath(
                        [os.path.realpath(full_path), root_realpath]
                    )
                    == root_realpath
                ):
                    cleaned = clean_project_name(entry)
                    if cleaned not in seen_names:
                        seen_names.add(cleaned)
                        found.append((cleaned, full_path))
            except (OSError, ValueError) as e:
                logging.warning(f"Skipping unreadable or unresolvable project entry {entry!r} in {project_root}: {e}")
                continue
    return found


def add_custom_project_folder(
    folder_path: str, custom_name: Optional[str] = None
) -> tuple[str, str]:
    raw = (folder_path or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Folder path is required")
    if "\x00" in raw:
        raise ValueError("Invalid folder path")

    abs_path = os.path.abspath(os.path.expanduser(os.path.expandvars(raw)))
    if not os.path.isdir(abs_path):
        raise FileNotFoundError(f"Folder does not exist: {abs_path}")

    target_realpath = os.path.normcase(os.path.realpath(abs_path))

    # If already discovered under PROJECTS_ROOTS, return the existing project gracefully.
    root_entries = _discover_root_project_entries()
    for proj_name, proj_path in root_entries:
        try:
            if os.path.normcase(os.path.realpath(proj_path)) == target_realpath:
                return proj_name, proj_path
        except OSError:
            continue

    custom_entries = _load_custom_projects()
    for entry in custom_entries:
        try:
            if os.path.normcase(os.path.realpath(entry["path"])) == target_realpath:
                return entry["name"], entry["path"]
        except OSError:
            continue

    existing_names = {name.casefold() for name, _ in root_entries} | {
        entry["name"].casefold() for entry in custom_entries
    }

    if custom_name and custom_name.strip():
        display_name = clean_project_name(validate_new_project_name(custom_name))
        if display_name.casefold() in existing_names:
            raise FileExistsError(f"A project named {display_name!r} already exists")
    else:
        trimmed = abs_path.rstrip("\\/")
        base = os.path.basename(trimmed)
        if not base:
            # e.g. drive root "C:" or "/"
            drive_label = trimmed.replace(":", "").strip()
            base = f"Drive_{drive_label}" if drive_label else "Root"
        base = clean_project_name(base)
        display_name = base
        counter = 2
        while display_name.casefold() in existing_names:
            display_name = f"{base} ({counter})"
            counter += 1

    custom_entries.append({"name": display_name, "path": abs_path})
    _save_custom_projects(custom_entries)
    return display_name, abs_path


def remove_custom_project_folder(project_name: str) -> bool:
    target = (project_name or "").strip()
    if not target:
        return False
    custom_entries = _load_custom_projects()
    remaining = [
        entry for entry in custom_entries if entry["name"].casefold() != target.casefold()
    ]
    if len(remaining) == len(custom_entries):
        return False
    _save_custom_projects(remaining)
    return True


def _open_native_folder_dialog(initial_dir: Optional[str] = None) -> Optional[str]:
    """Open an OS native folder picker dialog in a short-lived subprocess."""
    script = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "init_dir = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None\n"
        "opts = {'title': 'Select Workspace Folder'}\n"
        "if init_dir:\n"
        "    opts['initialdir'] = init_dir\n"
        "selected = filedialog.askdirectory(**opts)\n"
        "root.destroy()\n"
        "if selected:\n"
        "    sys.stdout.write(selected)\n"
    )
    init_arg = initial_dir if (initial_dir and os.path.isdir(initial_dir)) else ""
    proc = subprocess.run(
        [sys.executable, "-c", script, init_arg],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        raise RuntimeError(err or "Native folder picker failed to open")
    selected = (proc.stdout or "").strip()
    return os.path.normpath(selected) if selected else None


# Helper: Get projects from explicitly configured workspace roots + custom added folders.
def get_desktop_projects():
    projects = [name for name, _ in _discover_root_project_entries()]
    seen_lower = {p.casefold() for p in projects}
    for entry in _load_custom_projects():
        name = entry["name"]
        if name.casefold() not in seen_lower:
            projects.append(name)
            seen_lower.add(name.casefold())
    return projects


def resolve_project_directory(project_id: str) -> str:
    if not project_id:
        raise ValueError(f"Invalid project ID: {project_id!r}")
    try:
        if os.path.basename(project_id) != project_id:
            raise ValueError(f"Invalid project ID: {project_id!r}")
    except (OSError, ValueError) as e:
        raise ValueError(f"Invalid project ID: {project_id!r}") from e

    for project_root in PROJECTS_ROOTS:
        try:
            if not os.path.isdir(project_root):
                continue
            root_realpath = os.path.realpath(project_root)
            entries = os.listdir(project_root)
        except OSError as e:
            logging.error(f"Error reading project root {project_root}: {e}")
            continue
        for entry in entries:
            try:
                full_path = os.path.join(project_root, entry)
                if not os.path.isdir(full_path) or entry.startswith(".") or entry in IGNORED_SYSTEM_DIRS:
                    continue
                if clean_project_name(entry) == project_id:
                    resolved_path = os.path.realpath(full_path)
                    if os.path.commonpath([resolved_path, root_realpath]) == root_realpath:
                        return full_path
            except (OSError, ValueError):
                continue

    for entry in _load_custom_projects():
        if entry["name"] == project_id and os.path.isdir(entry["path"]):
            return entry["path"]

    # Safe fallback specifically for default 'agy' project ID from mobile app
    if project_id == "agy":
        for project_root in PROJECTS_ROOTS:
            try:
                candidate = os.path.join(project_root, "KookAI")
                if os.path.isdir(candidate):
                    return candidate
            except (OSError, ValueError):
                pass
        return os.getcwd()

    raise ValueError(
        f"Unknown project {project_id!r}; it is not inside a configured project root"
    )


def resolve_workspace_dir_safely(workspace_str: str) -> str:
    """Safely resolve a workspace string (which may be an absolute path or a project name) to a directory."""
    try:
        if (
            workspace_str
            and len(workspace_str.encode("utf-8")) <= 4096
            and all(len(part.encode("utf-8")) <= 255 for part in workspace_str.replace("\\", "/").split("/"))
            and os.path.isabs(workspace_str)
            and os.path.isdir(workspace_str)
        ):
            return workspace_str
    except (OSError, ValueError):
        pass
    project_id = clean_project_name(workspace_str or "agy")
    try:
        return resolve_project_directory(project_id)
    except Exception:
        return os.getcwd()


def get_conversation_project(conversation_id: str) -> Optional[str]:
    meta = _load_conversation_metadata().get(conversation_id)
    if meta and meta.get("project"):
        return clean_project_name(meta["project"])
    canonical = get_canonical_conversation(conversation_id)
    if canonical and canonical.get("project"):
        return clean_project_name(canonical["project"])

    hist_paths = [
        os.path.join(base_dir, "history.jsonl") for base_dir in ALL_ANTIGRAVITY_CLI_DIRS
    ]
    for hist_path in hist_paths:
        if not os.path.exists(hist_path):
            continue
        try:
            with open(hist_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        if data.get("conversationId") == conversation_id:
                            workspace_path = data.get("workspace", "")
                            if workspace_path:
                                return clean_project_name(os.path.basename(workspace_path))
                    except:
                        pass
        except:
            pass
    return None

def infer_project_from_conversation_artifacts(folder: str) -> Optional[str]:
    desktop_prefix = DESKTOP_DIR + os.sep
    candidates = {}
    artifact_patterns = [
        os.path.join(folder, ".system_generated/tasks/*.log"),
        os.path.join(folder, ".system_generated/messages/*.json"),
    ]

    for pattern in artifact_patterns:
        for artifact_path in glob.glob(pattern):
            try:
                with open(artifact_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            pattern = rf"(?:/Users/[^/]+/Desktop/|{re.escape(DESKTOP_DIR)}/)([A-Za-z0-9._ -]+)"
            for match in re.finditer(pattern, content):
                raw_name = match.group(1).split("/")[0].strip()
                if not raw_name or raw_name.startswith("."):
                    continue
                project = clean_project_name(raw_name)
                candidates[project] = candidates.get(project, 0) + 1

    if not candidates:
        return None
    return max(candidates.items(), key=lambda item: item[1])[0]

_real_convo_summary_cache_lock = threading.Lock()
_real_convo_summary_cache: dict[tuple, Optional[tuple[str, str, float]]] = {}


def _load_history_cid_to_project() -> dict[str, str]:
    cid_to_project: dict[str, str] = {}
    for base_dir in _dedupe_cli_dirs(ALL_ANTIGRAVITY_CLI_DIRS):
        hist_path = os.path.join(base_dir, "history.jsonl")
        if os.path.exists(hist_path):
            try:
                with open(hist_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            data = json.loads(line.strip())
                            cid = data.get("conversationId")
                            workspace = data.get("workspace", "")
                            if cid and workspace:
                                pname = os.path.basename(workspace)
                                cid_to_project[cid] = clean_project_name(pname)
                        except Exception:
                            pass
            except Exception:
                pass
    return cid_to_project


def _resolve_transcript_path(folder: str) -> Optional[str]:
    transcript_path = os.path.join(folder, ".system_generated/logs/transcript_full.jsonl")
    if os.path.exists(transcript_path):
        return transcript_path
    transcript_path = os.path.join(folder, ".system_generated/logs/transcript.jsonl")
    if os.path.exists(transcript_path):
        return transcript_path
    return None


def _extract_user_prompt_and_project(scontent: str) -> tuple[str, Optional[str]]:
    match = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", scontent, re.DOTALL)
    prompt = match.group(1).strip() if match else scontent.strip()
    transcript_project: Optional[str] = None
    context_match = re.match(
        r"Selected KookAI project/workspace:\s*(.*?)\n"
        r"Workspace directory:\s*(.*?)\n\n"
        r"User message:\n(.*)\Z",
        prompt,
        re.DOTALL,
    )
    if context_match:
        transcript_project = clean_project_name(context_match.group(1).strip())
        prompt = context_match.group(3).strip()
    return prompt, transcript_project


def _format_conversation_title(raw_title: str) -> str:
    clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", raw_title).strip()
    if not clean_title:
        clean_title = "Image Attachment"
    if len(clean_title) > 40:
        clean_title = clean_title[:40] + "..."
    return clean_title


def _parse_real_conversation_folder(
    folder: str,
    cid: str,
    cid_to_project: dict[str, str],
    meta_records: dict,
    *,
    include_messages: bool = False,
    filter_non_user: bool = True,
) -> Optional[dict]:
    transcript_path = _resolve_transcript_path(folder)
    if not transcript_path:
        return None

    if not include_messages:
        try:
            st = os.stat(transcript_path)
        except OSError:
            return None
        history_project = cid_to_project.get(cid)
        cache_key = (transcript_path, st.st_mtime_ns, st.st_size, history_project)
        with _real_convo_summary_cache_lock:
            cached_hit = cache_key in _real_convo_summary_cache
            cached_summary = _real_convo_summary_cache.get(cache_key)

        if not cached_hit:
            first_msg_content: Optional[str] = None
            transcript_project: Optional[str] = None
            try:
                with open(transcript_path, "rb") as f:
                    for raw_line in f:
                        has_user = b'"USER_INPUT"' in raw_line
                        if not has_user and (
                            first_msg_content is not None or b'"PLANNER_RESPONSE"' not in raw_line
                        ):
                            continue
                        try:
                            step = json.loads(raw_line)
                        except Exception:
                            continue
                        stype = step.get("type")
                        scontent = step.get("content", "")
                        if not scontent:
                            continue
                        if stype == "USER_INPUT":
                            prompt, parsed_project = _extract_user_prompt_and_project(scontent)
                            if parsed_project and transcript_project is None:
                                transcript_project = parsed_project
                            if first_msg_content is None:
                                first_msg_content = prompt
                            if transcript_project is not None:
                                break
                        elif stype == "PLANNER_RESPONSE" and first_msg_content is None:
                            first_msg_content = scontent.strip()

                is_user_convo = (transcript_project is not None) or (cid in cid_to_project)
                if not first_msg_content or (filter_non_user and not is_user_convo):
                    cached_summary = None
                else:
                    clean_title = _format_conversation_title(first_msg_content)
                    project = (
                        transcript_project
                        or infer_project_from_conversation_artifacts(folder)
                        or history_project
                        or "agy"
                    )
                    cached_summary = (clean_title, project, st.st_mtime)
            except Exception as e:
                logging.error(f"Error parsing conversation {cid}: {e}")
                return None

            with _real_convo_summary_cache_lock:
                _real_convo_summary_cache[cache_key] = cached_summary

        if cached_summary is None:
            return None

        clean_title, project, mtime = cached_summary
        meta = meta_records.get(cid, {})
        return {
            "id": cid,
            "title": clean_title,
            "project": project,
            "timestamp": mtime,
            "model": meta.get("model"),
            "provider": meta.get("provider", "agy"),
            "effort": meta.get("effort"),
            "speed": meta.get("speed"),
            "thinking": meta.get("thinking"),
        }

    # Full transcript mode (with messages + media correlation)
    media_files = []
    transcript_project = None
    for fpath in glob.glob(os.path.join(folder, "media__*")):
        try:
            ts_part = os.path.basename(fpath).split("__")[1].split(".")[0]
            media_files.append((fpath, float(ts_part) / 1000.0))
        except Exception:
            pass
    media_files.sort(key=lambda x: x[1])

    messages = []
    try:
        mtime = os.path.getmtime(transcript_path)
        prev_user_ts = 0.0
        with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    step = json.loads(line.strip())
                    stype = step.get("type")
                    scontent = step.get("content", "")

                    if stype == "USER_INPUT" and scontent:
                        created_str = step.get("created_at")
                        try:
                            dt = datetime.datetime.strptime(
                                created_str, "%Y-%m-%dT%H:%M:%SZ"
                            ).replace(tzinfo=datetime.timezone.utc)
                            ts = dt.timestamp()
                        except Exception:
                            ts = mtime

                        step_media = [
                            mpath for mpath, mts in media_files if prev_user_ts < mts <= (ts + 10.0)
                        ]
                        prompt, parsed_project = _extract_user_prompt_and_project(scontent)
                        if parsed_project:
                            transcript_project = parsed_project

                        media_md = ""
                        if step_media:
                            media_md = (
                                "\n".join([f"![Attached Image]({_to_local_file_uri(p)})" for p in step_media])
                                + "\n\n"
                            )

                        messages.append({
                            "role": "user",
                            "content": media_md + prompt,
                        })
                        prev_user_ts = ts
                    elif stype == "PLANNER_RESPONSE" and scontent:
                        messages.append({"role": "assistant", "content": scontent.strip()})
                except Exception:
                    pass

        if not messages:
            return None

        is_user_convo = (transcript_project is not None) or (cid in cid_to_project)
        if filter_non_user and not is_user_convo:
            return None

        clean_title = _format_conversation_title(messages[0]["content"])
        project = (
            transcript_project
            or infer_project_from_conversation_artifacts(folder)
            or cid_to_project.get(cid, "agy")
        )
        meta = meta_records.get(cid, {})
        return {
            "id": cid,
            "title": clean_title,
            "project": project,
            "timestamp": mtime,
            "messages": messages,
            "model": meta.get("model"),
            "provider": meta.get("provider", "agy"),
            "effort": meta.get("effort"),
            "speed": meta.get("speed"),
            "thinking": meta.get("thinking"),
        }
    except Exception as e:
        logging.error(f"Error parsing conversation {cid}: {e}")
        return None


# Helper: Parse local conversation transcripts from brain folders
def get_real_conversations(include_messages: bool = False):
    cid_to_project = _load_history_cid_to_project()
    meta_records = _load_conversation_metadata()
    conversations = []
    seen_cids = set()

    for base_dir in _dedupe_cli_dirs(ALL_ANTIGRAVITY_CLI_DIRS):
        brain_dir = os.path.join(base_dir, "brain")
        if not os.path.isdir(brain_dir):
            continue
        try:
            entries = list(os.scandir(brain_dir))
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            cid = entry.name
            if cid in seen_cids:
                continue
            convo = _parse_real_conversation_folder(
                entry.path,
                cid,
                cid_to_project,
                meta_records,
                include_messages=include_messages,
                filter_non_user=True,
            )
            if convo is not None:
                seen_cids.add(cid)
                conversations.append(convo)

    conversations.sort(key=lambda x: x["timestamp"], reverse=True)
    return conversations


def get_real_conversation_by_id(cid: str) -> Optional[dict]:
    if not cid or os.path.basename(cid) != cid or ".." in cid or "/" in cid or "\\" in cid:
        return None
    cid_to_project = _load_history_cid_to_project()
    meta_records = _load_conversation_metadata()
    for base_dir in _dedupe_cli_dirs(ALL_ANTIGRAVITY_CLI_DIRS):
        folder = os.path.join(base_dir, "brain", cid)
        if not os.path.isdir(folder):
            continue
        convo = _parse_real_conversation_folder(
            folder,
            cid,
            cid_to_project,
            meta_records,
            include_messages=True,
            filter_non_user=False,
        )
        if convo is not None:
            return convo
    return None

# Map model string to agy supported string
def map_model_name(model_ui_name: str) -> str:
    catalog = load_runtime_model_catalog()
    model = resolve_catalog_model(catalog, model_ui_name)
    if not model:
        return model_ui_name or "Gemini 4 Argon (High)"
    cli_m = model.get("cli_model", "")
    return cli_m or model_ui_name

# Helper: Kill processes locking the sqlite database or executing agy for this conversation
def kill_processes_locking_db(conversation_id: str):
    cid = sanitize_conversation_id(conversation_id)
    db_files = []
    for base_dir in ALL_ANTIGRAVITY_CLI_DIRS:
        db_files.extend([
            os.path.join(base_dir, f"conversations/{cid}.db"),
            os.path.join(base_dir, f"conversations/{cid}.db-wal"),
            os.path.join(base_dir, f"conversations/{cid}.db-shm"),
        ])
    if os.name != "nt":
        for db_path in db_files:
            try:
                if not os.path.exists(db_path):
                    continue
            except (OSError, ValueError):
                continue
            try:
                # lsof is available on the Unix platforms supported by the server.
                res = subprocess.run(["lsof", "-t", db_path], capture_output=True, text=True, timeout=5)
                if res.returncode == 0:
                    pids = res.stdout.strip().split()
                    for pid_str in pids:
                        try:
                            pid = int(pid_str)
                            if pid != os.getpid():
                                logging.info(f"Killing process {pid} locking database {db_path}")
                                try:
                                    import psutil
                                    parent = psutil.Process(pid)
                                    for child in parent.children(recursive=True):
                                        try:
                                            child.kill()
                                        except Exception:
                                            pass
                                except Exception:
                                    pass
                                os.kill(pid, 9)
                        except Exception as e:
                            logging.error(f"Failed to kill locking process {pid_str}: {e}")
            except Exception as e:
                logging.error(f"Error running lsof for DB {db_path}: {e}")
            
    # 2. Kill via ps scan for agy CLI processes containing conversation ID
    try:
        if os.name == "nt":
            # Windows has no `ps -ef`; query process command lines through PowerShell.
            # Keep the conversation ID in the environment so it is never interpolated
            # into the PowerShell command.
            environment = os.environ.copy()
            environment["KOOKAI_TARGET_CONVERSATION_ID"] = conversation_id
            command = (
                "$target = $env:KOOKAI_TARGET_CONVERSATION_ID; "
                "Get-CimInstance Win32_Process | "
                "Where-Object { $_.Name -ieq 'agy.exe' -and $_.CommandLine "
                "-and $_.CommandLine.Contains($target) } | "
                "ForEach-Object { $_.ProcessId }"
            )
            process_result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True,
                text=True,
                timeout=5,
                env=environment,
                **hidden_subprocess_kwargs(),
            )
            process_ids = process_result.stdout.split() if process_result.returncode == 0 else []
        else:
            process_result = subprocess.run(["ps", "-ef"], capture_output=True, text=True, timeout=5)
            process_ids = []
            if process_result.returncode == 0:
                for line in process_result.stdout.splitlines():
                    if "agy" in line and conversation_id in line:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            process_ids.append(parts[1])

        for pid_str in process_ids:
            try:
                pid = int(pid_str)
                if pid != os.getpid():
                    logging.info(f"Killing matching agy process {pid} for conversation {conversation_id}")
                    try:
                        import psutil
                        parent = psutil.Process(pid)
                        for child in parent.children(recursive=True):
                            try:
                                child.kill()
                            except Exception:
                                pass
                    except Exception:
                        pass
                    os.kill(pid, 9)
            except (TypeError, ValueError):
                logging.warning(f"Ignoring invalid agy process ID: {pid_str}")
            except OSError as e:
                logging.warning(f"Failed to kill matching agy process {pid_str}: {e}")
    except FileNotFoundError as e:
        logging.warning(f"Process scan is unavailable on this platform: {e}")
    except Exception as e:
        logging.error(f"Error scanning for agy processes: {e}")


def kill_process_tree(proc: subprocess.Popen, process_group_id=None):
    """Safely and completely terminate a subprocess and all of its child/background processes."""
    pid = proc.pid
    try:
        import psutil
        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except Exception:
                    pass
            parent.kill()
        except Exception:
            pass
    except ImportError:
        pass

    if os.name != "nt":
        try:
            pgid = process_group_id if process_group_id is not None else os.getpgid(pid)
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    else:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=5,
                **hidden_subprocess_kwargs(),
            )
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        logging.warning("Timed-out CLI process did not exit after being killed: pid=%s", pid)


# Helper: Run agy with conversation ID
def classify_cli_progress_line(source: str, line: str):
    # Strip ANSI escape sequences (like colors and cursor movements)
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    clean = ansi_escape.sub('', line or "").strip()
    if not clean:
        return None

    # Limit line length to keep UI clean and prevent payload bloat
    if len(clean) > 150:
        clean = clean[:147] + "..."

    lower = clean.lower()
    error_terms = (
        "error", "failed", "failure", "exception", "traceback", "timeout",
        "denied", "unauthorized", "forbidden", "not found", "locked",
        "invalid", "cannot", "could not", "warning", "warn"
    )

    if any(term in lower for term in error_terms):
        return {"type": "error", "message": clean}
        
    return {"type": "progress", "message": clean}


def run_agent_command(
    cmd,
    cwd_path,
    timeout=AGY_CLI_TIMEOUT,
    max_runtime=AGY_CLI_MAX_RUNTIME,
    progress_callback=None,
    progress_line_classifier=classify_cli_progress_line,
    raw_line_callback=None,
    stdin_text=None,
    env=None,
    cancel_event=None,
    task_id=None,
    profile_id=None,
    activity_probe=None,
):
    tid = task_id or current_task_id_var.get()
    if cancel_event is None and tid:
        cancel_event = chat_task_cancel_events.get(tid)

    if cancel_event and cancel_event.is_set():
        raise AgentCommandCancelled("Prompt execution was cancelled by user")

    if profile_id:
        try:
            env = get_profile_scoped_env(profile_id, base_env=env)
        except Exception as exc:
            logging.warning("Failed to apply profile environment for %s: %s", profile_id, exc)

    popen_kwargs = hidden_subprocess_kwargs()
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cwd=cwd_path,
        env=env,
        **popen_kwargs,
    )
    process_group_id = proc.pid if os.name != "nt" else None
    if tid:
        with chat_task_active_procs_lock:
            chat_task_active_procs[tid] = (proc, process_group_id)

    output_queue = queue.Queue()
    stdout_capture = {"chunks": deque(), "chars": 0, "total": 0, "truncated": False}
    stderr_capture = {"chunks": deque(), "chars": 0, "total": 0, "truncated": False}
    capture_lock = threading.Lock()
    stop_capture = threading.Event()
    start_time = time.monotonic()
    last_activity = {"time": start_time}

    def append_capture(capture, line):
        with capture_lock:
            original_len = len(line)
            if original_len > AGY_CLI_MAX_CAPTURE_CHARS:
                line = line[-AGY_CLI_MAX_CAPTURE_CHARS:]
                capture["truncated"] = True
            capture["chunks"].append(line)
            capture["chars"] += len(line)
            capture["total"] += original_len
            while capture["chars"] > AGY_CLI_MAX_CAPTURE_CHARS and capture["chunks"]:
                removed = capture["chunks"].popleft()
                capture["chars"] -= len(removed)
                capture["truncated"] = True

    def capture_text(capture):
        with capture_lock:
            text = "".join(capture["chunks"])
            if capture["truncated"]:
                return (
                    f"[... output truncated to last {AGY_CLI_MAX_CAPTURE_CHARS} chars "
                    f"from {capture['total']} chars ...]\n{text}"
                )
            return text

    def reader(pipe, source, capture):
        try:
            for line in iter(pipe.readline, ""):
                if stop_capture.is_set():
                    break
                last_activity["time"] = time.monotonic()
                append_capture(capture, line)
                if raw_line_callback:
                    try:
                        raw_line_callback(source, line.rstrip("\n"))
                    except Exception as e:
                        logging.debug(f"Raw CLI line callback failed: {e}")
                output_queue.put((source, line.rstrip("\n")))
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    stdout_thread = threading.Thread(target=reader, args=(proc.stdout, "stdout", stdout_capture), daemon=True)
    stderr_thread = threading.Thread(target=reader, args=(proc.stderr, "stderr", stderr_capture), daemon=True)
    stdout_thread.start()
    stderr_thread.start()

    if stdin_text is not None and proc.stdin:
        def write_stdin():
            try:
                proc.stdin.write(stdin_text)
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        threading.Thread(target=write_stdin, daemon=True).start()

    output_drain_deadline = None
    try:
        while True:
            if cancel_event and cancel_event.is_set():
                if proc.poll() is None:
                    kill_process_tree(proc, process_group_id)
                raise AgentCommandCancelled("Prompt execution was cancelled by user")

            try:
                source, line = output_queue.get(timeout=0.05)
                event = progress_line_classifier(source, line)
                if event and progress_callback:
                    progress_callback(event["type"], event["message"])
            except queue.Empty:
                pass

            now = time.monotonic()
            if proc.poll() is not None:
                if cancel_event and cancel_event.is_set():
                    raise AgentCommandCancelled("Prompt execution was cancelled by user")
                # A detached/background child may inherit the CLI's output pipes.
                # Give the direct process's buffered output a brief chance to drain,
                # then return without waiting for descendants to close those pipes.
                if output_drain_deadline is None:
                    output_drain_deadline = now + 0.1
                readers_finished = not stdout_thread.is_alive() and not stderr_thread.is_alive()
                if readers_finished and output_queue.empty():
                    break
                if now >= output_drain_deadline:
                    break
                continue

            timeout_reason = None
            timeout_limit = None
            if timeout > 0 and now - last_activity["time"] > timeout and activity_probe is not None:
                try:
                    probed = activity_probe()
                    if isinstance(probed, (int, float)) and not isinstance(probed, bool):
                        age = max(0.0, time.time() - float(probed))
                        candidate_mono = now - age
                        if candidate_mono > last_activity["time"]:
                            last_activity["time"] = candidate_mono
                    elif probed:
                        last_activity["time"] = now
                except Exception as probe_exc:
                    logging.debug(f"CLI activity probe failed: {probe_exc}")
            if timeout > 0 and now - last_activity["time"] > timeout:
                timeout_reason = "idle"
                timeout_limit = timeout
            elif max_runtime > 0 and now - start_time > max_runtime:
                timeout_reason = "max_runtime"
                timeout_limit = max_runtime

            if proc.poll() is None and timeout_reason:
                kill_process_tree(proc, process_group_id)
                timeout_join_deadline = time.monotonic() + 0.2
                stdout_thread.join(timeout=max(0, timeout_join_deadline - time.monotonic()))
                stderr_thread.join(timeout=max(0, timeout_join_deadline - time.monotonic()))
                raise AgentCommandTimeout(
                    cmd,
                    timeout_limit,
                    timeout_reason,
                    output=capture_text(stdout_capture),
                    stderr=capture_text(stderr_capture)
                )
    finally:
        if tid:
            with chat_task_active_procs_lock:
                if chat_task_active_procs.get(tid) == (proc, process_group_id):
                    chat_task_active_procs.pop(tid, None)
        stop_capture.set()

    # Do not synchronously close an inherited pipe from this thread: on POSIX a
    # reader blocked in readline may remain blocked until a background child exits.
    join_deadline = time.monotonic() + 0.1
    stdout_thread.join(timeout=max(0, join_deadline - time.monotonic()))
    stderr_thread.join(timeout=max(0, join_deadline - time.monotonic()))

    while not output_queue.empty():
        try:
            source, line = output_queue.get_nowait()
            event = progress_line_classifier(source, line)
            if event and progress_callback:
                progress_callback(event["type"], event["message"])
        except queue.Empty:
            break

    if cancel_event and cancel_event.is_set():
        raise AgentCommandCancelled("Prompt execution was cancelled by user")

    return subprocess.CompletedProcess(
        cmd,
        proc.returncode if proc.returncode is not None else 0,
        stdout=capture_text(stdout_capture),
        stderr=capture_text(stderr_capture)
    )


def _make_agy_disk_activity_probe(cmd, launch_wall_time: float):
    """Detect active `agy --print` tool execution via transcript/DB/task-log mtimes.

    In `--output-format text`, `agy --print` can run long stretches of synchronous
    tool calls without emitting stdout/stderr while continuously writing to its
    conversation DB, `transcript.jsonl`, and background `tasks/*.log`.
    """
    explicit_cid: Optional[str] = None
    tokens = list(cmd or ())
    for idx, token in enumerate(tokens):
        if token in ("--conversation", "--resume", "-r") and idx + 1 < len(tokens):
            val = str(tokens[idx + 1] or "").strip()
            if val:
                explicit_cid = val
            break

    state = {"last_mtime": float(launch_wall_time)}
    floor_wall = float(launch_wall_time) - 2.0

    def _max_cid_mtime(base_dir: str, cid: str) -> float:
        best = 0.0
        for rel in (
            os.path.join("conversations", f"{cid}.db"),
            os.path.join("conversations", f"{cid}.db-wal"),
            os.path.join("brain", cid, ".system_generated", "logs", "transcript.jsonl"),
            os.path.join("brain", cid, ".system_generated", "logs", "transcript_full.jsonl"),
        ):
            p = os.path.join(base_dir, rel)
            try:
                mt = os.path.getmtime(p)
                if mt > best:
                    best = mt
            except OSError:
                pass
        tasks_dir = os.path.join(base_dir, "brain", cid, ".system_generated", "tasks")
        try:
            with os.scandir(tasks_dir) as entries:
                for entry in entries:
                    try:
                        mt = entry.stat().st_mtime
                        if mt > best:
                            best = mt
                    except OSError:
                        pass
        except OSError:
            pass
        return best

    def probe():
        best_mtime = state["last_mtime"]
        for base_dir in ALL_ANTIGRAVITY_CLI_DIRS:
            if not base_dir:
                continue
            if explicit_cid:
                mt = _max_cid_mtime(base_dir, explicit_cid)
                if mt > best_mtime:
                    best_mtime = mt
            conv_dir = os.path.join(base_dir, "conversations")
            try:
                with os.scandir(conv_dir) as entries:
                    for entry in entries:
                        if not entry.name.endswith((".db", ".db-wal")):
                            continue
                        try:
                            mt = entry.stat().st_mtime
                        except OSError:
                            continue
                        if mt > best_mtime:
                            best_mtime = mt
            except OSError:
                pass
            brain_dir = os.path.join(base_dir, "brain")
            try:
                with os.scandir(brain_dir) as entries:
                    for entry in entries:
                        try:
                            st = entry.stat()
                        except OSError:
                            continue
                        if not entry.is_dir():
                            continue
                        if st.st_mtime < floor_wall and st.st_ctime < floor_wall:
                            continue
                        mt = _max_cid_mtime(base_dir, entry.name)
                        if mt > best_mtime:
                            best_mtime = mt
            except OSError:
                pass
        if best_mtime > state["last_mtime"] + 1e-6:
            state["last_mtime"] = best_mtime
            return best_mtime
        return False

    return probe


def run_agy_command(cmd, cwd_path, timeout=AGY_CLI_TIMEOUT, progress_callback=None, profile_id=None):
    return run_agent_command(
        cmd,
        cwd_path,
        timeout=timeout,
        progress_callback=progress_callback,
        progress_line_classifier=classify_cli_progress_line,
        profile_id=profile_id,
        activity_probe=_make_agy_disk_activity_probe(cmd, time.time()),
    )

ATTACHED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".heic",
    ".heif",
    ".avif",
    ".tif",
    ".tiff",
    ".svg",
}
DIRECT_VISION_RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_DIRECT_VISION_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
_HISTORY_FILE_IMAGE_MD_RE = re.compile(r"!\[Attached Image\]\((file://[^)\s]+)\)")


def _collect_media_dirs(
    media_paths: Optional[List[str]],
    exclude_dir: Optional[str] = None,
) -> List[str]:
    """Return unique existing parent directories for attached media files."""
    excluded_key = os.path.normcase(os.path.abspath(exclude_dir)) if exclude_dir else ""
    seen: set[str] = set()
    dirs: List[str] = []
    for raw_path in media_paths or ():
        clean = str(raw_path or "").strip()
        if not clean:
            continue
        abs_path = os.path.abspath(clean)
        parent_dir = os.path.dirname(abs_path)
        if not parent_dir or not os.path.isdir(parent_dir):
            continue
        norm_key = os.path.normcase(parent_dir)
        if norm_key == excluded_key or norm_key in seen:
            continue
        seen.add(norm_key)
        dirs.append(parent_dir)
    return dirs


def _sanitize_agy_history_media_markdown(text: str) -> tuple[str, List[str]]:
    """Rewrite ``![Attached Image](file:///...)`` in synthesized history into plain paths.

    ``agy --print`` terminates with an error when ``file://`` image Markdown appears in
    its non-interactive prompt. Converting prior image links into plain filesystem tags
    keeps non-continued/failover ``agy`` turns crash-free while preserving image paths.
    """
    if not text or "file://" not in text:
        return text, []
    extracted: List[str] = []

    def _replace(match: re.Match) -> str:
        raw_uri = match.group(1)
        local_path = _strip_file_uri_prefix(urllib.parse.unquote(raw_uri))
        if local_path:
            norm_path = os.path.normpath(local_path)
            extracted.append(norm_path)
            return f"[Attached Image File: {norm_path}]"
        return "[Attached Image]"

    return _HISTORY_FILE_IMAGE_MD_RE.sub(_replace, text), extracted


def _build_local_direct_multimodal_content(message: str, image_paths: List[str]) -> List[dict]:
    """Encode local raster images into OpenAI-compatible ``image_url`` blocks for direct vision."""
    import base64

    blocks: List[dict] = []
    text_part = (message or "").strip() or "Please inspect and analyze the attached image(s)."
    blocks.append({"type": "text", "text": text_part})
    image_count = 0
    for raw_path in image_paths:
        clean = str(raw_path or "").strip()
        if not clean:
            continue
        ext = os.path.splitext(clean)[1].lower()
        if ext not in DIRECT_VISION_RASTER_EXTENSIONS or not os.path.isfile(clean):
            raise ValueError(
                f"Direct local vision supports existing PNG/JPEG/WEBP/GIF/BMP images (got '{os.path.basename(clean)}')"
            )
        mime = _DIRECT_VISION_MIME_BY_EXT.get(ext, "image/png")
        with open(clean, "rb") as img_file:
            encoded = base64.b64encode(img_file.read()).decode("ascii")
        blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
        image_count += 1
    if image_count == 0:
        raise ValueError("No readable image files were found for local vision completion")
    return blocks


def run_agy_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    progress_callback=None,
    profile_id: Optional[str] = None,
    image_paths: Optional[List[str]] = None,
):
    mapped_model = map_model_name(model_ui_name)
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)

    def command_output(result):
        return "\n".join(part for part in [
            (result.stderr or "").strip(),
            (result.stdout or "").strip()
        ] if part)

    def is_recoverable_conversation_error(result):
        # If exit code is 0, stdout contains the assistant's valid response.
        # Only treat exit code 0 as an error if stderr explicitly contains fatal errors,
        # or stdout contains explicit agy agent fatal termination banners.
        # Do NOT match generic words like 'timeout' or 'locked' in stdout on exit code 0.
        if result.returncode == 0:
            stderr_text = (result.stderr or "").lower()
            stdout_text = (result.stdout or "").lower()
            fatal_explicit_errors = (
                "agent execution terminated due to error",
                "terminated due to error",
                "trajectory not found",
                "failed to create conversation",
                "failed to get conversation",
                "database is locked",
                "stream goroutine exited",
            )
            if any(err in stderr_text for err in fatal_explicit_errors):
                return True
            if any(err in stdout_text for err in ("agent execution terminated due to error", "terminated due to error")):
                return True
            return False

        output = command_output(result).lower()
        return (
            "trajectory not found" in output
            or "failed to send message" in output
            or "conversation not found" in output
            or "database is locked" in output
            or "locked" in output
            or "agent execution terminated due to error" in output
            or "terminated due to error" in output
            or "failed to create conversation" in output
            or "failed to get conversation" in output
            or "timeout waiting for response" in output
            or "timeout" in output
            or "timed out" in output
            or "deadline exceeded" in output
            or "context deadline exceeded" in output
            or "connection reset" in output
            or "broken pipe" in output
            or "server shutting down" in output
            or "stream goroutine exited" in output
        )
    
    # Resolve temporary frontend ID if mapped
    mapping_key = f"{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key) or convo_id_mapping.get(conversation_id) or conversation_id
    
    # Get current DB list before running command
    before_dbs = get_existing_db_ids()
    
    # Decide if we continue an existing conversation
    use_continue = (actual_cid in before_dbs) and not actual_cid.startswith("temp_")
    if use_continue:
        existing_project = get_conversation_project(actual_cid)
        if existing_project and existing_project != project_id:
            logging.info(f"Conversation {actual_cid} belongs to {existing_project}; starting new conversation in {project_id}.")
            use_continue = False

    history_context = ""
    history_media_paths: List[str] = []
    if not use_continue:
        prior_messages = in_memory_chats.get(actual_cid) or in_memory_chats.get(conversation_id)
        if not prior_messages:
            canonical = get_canonical_conversation(actual_cid) or get_canonical_conversation(conversation_id)
            if canonical and canonical.get("messages"):
                prior_messages = canonical["messages"]
        if prior_messages:
            history_lines = []
            for msg in prior_messages[-20:]:
                role = "User" if msg.get("role") == "user" else "Assistant"
                c = (msg.get("content") or "").strip()
                if c:
                    c, extracted_paths = _sanitize_agy_history_media_markdown(c)
                    if extracted_paths:
                        history_media_paths.extend(extracted_paths)
                    history_lines.append(f"[{role}]: {c}")
            if history_lines:
                history_context = (
                    "[Previous Conversation History]\n"
                    + "\n\n".join(history_lines)
                    + "\n[End of Previous Conversation History]\n\n"
                )

    message_with_context = (
        f"Selected KookAI project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"{history_context}"
        f"User message:\n{message}"
    )

    agy_path = (
        resolve_managed_cli_executable("agy")
        or os.path.expanduser("~/.local/bin/agy")
    )

    cmd = [
        agy_path,
        "--dangerously-skip-permissions",
        "--print-timeout", AGY_PRINT_TIMEOUT,
        "--model", mapped_model,
        "--project", project_id,
        "--add-dir", cwd_path
    ]
    for extra_dir in _collect_media_dirs(
        [*(image_paths or ()), *history_media_paths],
        exclude_dir=cwd_path,
    ):
        cmd.extend(["--add-dir", extra_dir])
    
    # Apply local sandbox constraint
    if target.lower() in ["local", "local sandbox", "sandbox"]:
        cmd.append("--sandbox")
        
    if use_continue:
        cmd += ["--conversation", actual_cid, "--continue"]

    cmd += ["--print", message_with_context]
        
    logging.info(f"Executing agy CLI in {cwd_path}: {' '.join(cmd)}")
    agy_launch_wall_time = time.time()
    prompt_needle = message.strip()[:200]

    def _read_transcript_first_input(cid: str) -> str:
        for base_dir in ALL_ANTIGRAVITY_CLI_DIRS:
            for rel_log in (
                ".system_generated/logs/transcript.jsonl",
                ".system_generated/logs/transcript_full.jsonl",
            ):
                tpath = os.path.join(base_dir, "brain", cid, rel_log)
                if not os.path.isfile(tpath):
                    continue
                try:
                    with open(tpath, "r", encoding="utf-8", errors="ignore") as tf:
                        chunks = []
                        for idx, raw_line in enumerate(tf):
                            if idx > 25:
                                break
                            try:
                                entry = json.loads(raw_line)
                                text_blob = str(entry.get("content") or "")
                            except Exception:
                                text_blob = raw_line
                            if text_blob:
                                chunks.append(text_blob)
                        if chunks:
                            return "\n".join(chunks)
                except OSError:
                    continue
        return ""

    def _transcript_matches_project(cid: str) -> bool:
        proj = get_conversation_project(cid)
        if proj:
            return proj == project_id
        marker_re = re.compile(
            r"Selected KookAI project/workspace:\s*([^\r\n\\]+)"
        )
        text_blob = _read_transcript_first_input(cid)
        if text_blob:
            m = marker_re.search(text_blob)
            if m and clean_project_name(m.group(1).strip()) == project_id:
                return True
        return False

    def _transcript_matches_prompt(cid: str) -> bool:
        if not prompt_needle:
            return False
        text_blob = _read_transcript_first_input(cid)
        if not text_blob:
            return False
        return (
            f"User message:\n{prompt_needle}" in text_blob
            or prompt_needle in text_blob
        )

    def _db_Timestamps(cid: str) -> tuple[float, float]:
        best_ctime = -1.0
        best_mtime = -1.0
        for base_dir in ALL_ANTIGRAVITY_CLI_DIRS:
            p = os.path.join(base_dir, f"conversations/{cid}.db")
            if os.path.exists(p):
                try:
                    ct = os.path.getctime(p)
                    mt = os.path.getmtime(p)
                    if mt > best_mtime:
                        best_mtime = mt
                        best_ctime = ct
                except OSError:
                    pass
        return best_ctime, best_mtime

    def select_newest_cid(candidate_ids):
        if not candidate_ids:
            return conversation_id
        with _claimed_agy_cids_lock:
            unclaimed = [cid for cid in candidate_ids if cid not in _claimed_agy_cids]
            if not unclaimed:
                # Never reuse a DB already claimed by another concurrent conversation;
                # keep this conversation isolated under its own ID instead of merging transcripts.
                return conversation_id
            pool = unclaimed
            project_matched = [cid for cid in pool if _transcript_matches_project(cid)]
            if project_matched:
                pool = project_matched
            prompt_matched = [cid for cid in pool if _transcript_matches_prompt(cid)]
            if prompt_matched:
                pool = prompt_matched
            if len(pool) == 1:
                chosen = pool[0]
                _claimed_agy_cids.add(chosen)
                return chosen
            # Disambiguate identical concurrent prompts in the same project by DB creation time closest to launch
            post_launch = []
            for cid in pool:
                ct, mt = _db_Timestamps(cid)
                if ct >= agy_launch_wall_time - 1.0:
                    post_launch.append((abs(ct - agy_launch_wall_time), -mt, cid))
            if post_launch:
                post_launch.sort(key=lambda item: (item[0], item[1]))
                chosen = post_launch[0][2]
                _claimed_agy_cids.add(chosen)
                return chosen
            newest = pool[0]
            newest_mtime = -1.0
            for cid in pool:
                _, mt = _db_Timestamps(cid)
                if mt > newest_mtime:
                    newest_mtime = mt
                    newest = cid
            _claimed_agy_cids.add(newest)
            return newest
    
    extra_agy_kwargs = {"profile_id": profile_id} if profile_id else {}
    try:
        agy_cmd_t0 = time.monotonic()
        result = run_agy_command(cmd, cwd_path, timeout=AGY_CLI_TIMEOUT, progress_callback=progress_callback, **extra_agy_kwargs)
        agy_cmd_elapsed_s = max(0.0, time.monotonic() - agy_cmd_t0)
        
        # Check stderr and stdout; agy can report conversation failures with exit code 0.
        if result.returncode != 0 or is_recoverable_conversation_error(result):
            err_msg = command_output(result) or "Unknown error"
            can_retry_session_recovery = (
                is_recoverable_conversation_error(result)
                and use_continue
                and (
                    AGY_RECOVERY_MAX_ELAPSED_SECONDS <= 0
                    or agy_cmd_elapsed_s < AGY_RECOVERY_MAX_ELAPSED_SECONDS
                )
            )
            if can_retry_session_recovery:
                logging.info(f"Trajectory/session {actual_cid} locked or error ({err_msg[:100]}). Attempting to kill locking processes...")
                kill_processes_locking_db(actual_cid)
                
                # Wait 500ms for lock to clear
                time.sleep(0.5)
                
                logging.info(f"Retrying command after clearing conversation lock: {' '.join(cmd)}")
                if progress_callback:
                    progress_callback("progress", "Retrying after clearing conversation lock...")
                try:
                    agy_cmd_t0 = time.monotonic()
                    result = run_agy_command(cmd, cwd_path, timeout=AGY_CLI_TIMEOUT, progress_callback=progress_callback, **extra_agy_kwargs)
                    agy_cmd_elapsed_s = max(0.0, time.monotonic() - agy_cmd_t0)
                except subprocess.TimeoutExpired:
                    result = subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: timeout waiting for response")

                # If it STILL fails after killing, do fallback to a new conversation
                if result.returncode != 0 or is_recoverable_conversation_error(result):
                    err_msg = command_output(result) or "Unknown error"
                    logging.info(f"Retry failed: {err_msg}. Falling back to a new conversation.")
                    fallback_cmd = []
                    skip_next = False
                    for token in cmd:
                        if skip_next:
                            skip_next = False
                            continue
                        if token == "--conversation":
                            skip_next = True
                            continue
                        if token in ("--continue", "-c"):
                            continue
                        fallback_cmd.append(token)

                    logging.info(f"Executing fallback agy CLI in {cwd_path}: {' '.join(fallback_cmd)}")
                    if progress_callback:
                        progress_callback("progress", "Starting a fresh conversation after retry failed...")
                    agy_cmd_t0 = time.monotonic()
                    result = run_agy_command(fallback_cmd, cwd_path, timeout=AGY_CLI_TIMEOUT, progress_callback=progress_callback, **extra_agy_kwargs)
                    agy_cmd_elapsed_s = max(0.0, time.monotonic() - agy_cmd_t0)
                    use_continue = False # We've started a new conversation
        
        # Scan for new DB ID if we started a new conversation
        resolved_cid = actual_cid if use_continue else conversation_id
        if not use_continue:
            after_dbs = get_existing_db_ids()
            new_ids = after_dbs - before_dbs
            if new_ids:
                resolved_cid = select_newest_cid(new_ids)
                convo_id_mapping[mapping_key] = resolved_cid
                convo_id_mapping[conversation_id] = resolved_cid
                convo_id_mapping[actual_cid] = resolved_cid
                logging.info(f"Resolved new conversation ID mapping: {mapping_key} -> {resolved_cid}")
            elif result.stdout:
                clean_stdout = result.stdout.strip()
                if clean_stdout.startswith("{") and clean_stdout.endswith("}"):
                    try:
                        parsed_json = json.loads(clean_stdout)
                        if isinstance(parsed_json, dict) and parsed_json.get("conversation_id"):
                            cid_from_json = parsed_json["conversation_id"]
                            if cid_from_json:
                                resolved_cid = cid_from_json
                                convo_id_mapping[mapping_key] = resolved_cid
                                convo_id_mapping[conversation_id] = resolved_cid
                                convo_id_mapping[actual_cid] = resolved_cid
                    except Exception:
                        pass
        
        if result.returncode == 0 and not is_recoverable_conversation_error(result):
            record_turn_metrics(
                _extract_latest_agy_turn_metrics(
                    resolved_cid, agy_launch_wall_time, agy_cmd_elapsed_s
                )
            )
            return result.stdout.strip(), resolved_cid
        else:
            err_msg = command_output(result) or "Unknown error"
            return f"⚠️ **agy CLI Error (Exit Code {result.returncode})**\n\n```\n{err_msg}\n```", resolved_cid
            
    except subprocess.TimeoutExpired as exc:
        agy_timeout_elapsed_s = max(0.0, time.monotonic() - agy_cmd_t0)
        if use_continue and (
            AGY_RECOVERY_MAX_ELAPSED_SECONDS <= 0
            or agy_timeout_elapsed_s < AGY_RECOVERY_MAX_ELAPSED_SECONDS
        ):
            logging.warning(f"agy CLI timed out while continuing conversation {actual_cid}. Attempting fallback to fresh conversation...")
            kill_processes_locking_db(actual_cid)
            if progress_callback:
                progress_callback("progress", "Conversation timed out; restarting in a fresh session...")
            try:
                fallback_cmd = []
                skip_next = False
                for token in cmd:
                    if skip_next:
                        skip_next = False
                        continue
                    if token == "--conversation":
                        skip_next = True
                        continue
                    if token in ("--continue", "-c"):
                        continue
                    fallback_cmd.append(token)
                fb_launch_wall = time.time()
                fb_t0 = time.monotonic()
                result = run_agy_command(fallback_cmd, cwd_path, timeout=AGY_CLI_TIMEOUT, progress_callback=progress_callback, **extra_agy_kwargs)
                fb_elapsed_s = max(0.0, time.monotonic() - fb_t0)
                if result.returncode == 0 and not is_recoverable_conversation_error(result):
                    after_dbs = get_existing_db_ids()
                    new_ids = after_dbs - before_dbs
                    resolved_cid = select_newest_cid(new_ids) if new_ids else conversation_id
                    convo_id_mapping[mapping_key] = resolved_cid
                    convo_id_mapping[conversation_id] = resolved_cid
                    convo_id_mapping[actual_cid] = resolved_cid
                    record_turn_metrics(
                        _extract_latest_agy_turn_metrics(
                            resolved_cid, fb_launch_wall, fb_elapsed_s
                        )
                    )
                    return result.stdout.strip(), resolved_cid
            except Exception as fb_err:
                logging.warning(f"Fresh session fallback after timeout failed: {fb_err}")
        return cli_timeout_message("agy", exc), actual_cid
    except Exception as e:
        return f"❌ **Execution Error**: Failed to run `agy` CLI. Details: `{str(e)}`", actual_cid

def run_codex_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    effort: str = "Medium",
    speed: str = "Standard",
    image_paths: Optional[List[str]] = None,
    progress_callback=None,
    profile_id: Optional[str] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"codex:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    effort_display, _ = normalize_codex_effort(effort, model_ui_name)
    speed_display, _ = normalize_codex_speed(speed, model_ui_name)

    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )
    if effort_display == "Ultra":
        message_with_context = (
            "[EXECUTION MODE: ULTRA]\n"
            "Use subagents for independent work that can run in parallel, then integrate and verify "
            "their results before answering. Do not spawn subagents for trivial work.\n\n"
            + message_with_context
        )

    def execute(run_conversation_id: Optional[str]):
        stream_result = {
            "session_id": None,
            "final_message": "",
            "errors": [],
            "out_tokens": 0,
            "in_tokens": 0,
            "saw_in": False,
        }
        tool_timing = {"active_start": None, "tool_wait_s": 0.0}

        def capture_codex_line(source: str, line: str):
            if source != "stdout":
                return
            now_ts = time.monotonic()
            try:
                raw_ev = json.loads(line.strip())
            except Exception:
                raw_ev = None
            if isinstance(raw_ev, dict):
                ev_type = raw_ev.get("type")
                item = raw_ev.get("item") if isinstance(raw_ev.get("item"), dict) else {}
                if item.get("type") in {"command_execution", "mcp_tool_call", "web_search"}:
                    if ev_type == "item.started" and tool_timing["active_start"] is None:
                        tool_timing["active_start"] = now_ts
                    elif ev_type == "item.completed" and tool_timing["active_start"] is not None:
                        tool_timing["tool_wait_s"] += max(0.0, now_ts - tool_timing["active_start"])
                        tool_timing["active_start"] = None
            parsed_line = parse_codex_jsonl(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["final_message"] = parsed_line["final_message"]
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])
            line_usage = parsed_line.get("usage")
            if isinstance(line_usage, dict) and line_usage.get("output_tokens"):
                stream_result["out_tokens"] += line_usage["output_tokens"]
                if line_usage.get("input_tokens") is not None:
                    stream_result["in_tokens"] += line_usage["input_tokens"]
                    stream_result["saw_in"] = True

        codex_path = resolve_codex_executable()
        cmd = build_codex_command(
            codex_path=codex_path,
            prompt=message_with_context,
            model_name=model_ui_name,
            effort=effort_display,
            speed=speed_display,
            target=target,
            conversation_id=run_conversation_id,
            image_paths=image_paths,
        )
        logging.info(
            "Executing Codex CLI in %s with model=%s effort=%s speed=%s target=%s resume=%s profile=%s",
            cwd_path,
            model_ui_name,
            effort_display,
            speed_display,
            target,
            bool(codex_session_id(run_conversation_id)),
            profile_id,
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_codex_progress_line,
            raw_line_callback=capture_codex_line,
            stdin_text=message_with_context,
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_codex_jsonl(result.stdout or "")
        usage = parsed.get("usage")
        if usage is None and stream_result["out_tokens"] > 0:
            usage = {"output_tokens": stream_result["out_tokens"]}
            if stream_result["saw_in"]:
                usage["input_tokens"] = stream_result["in_tokens"]
        llm_s = (
            wall_s - tool_timing["tool_wait_s"]
            if 0.0 < tool_timing["tool_wait_s"] < (wall_s - 0.02)
            else wall_s
        )
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": stream_result["final_message"] or parsed["final_message"],
            "errors": stream_result["errors"] or parsed["errors"],
            "usage": usage,
            "wall_s": wall_s,
            "llm_s": llm_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(
            part
            for part in [
                (result.stderr or "").strip(),
                "\n".join(parsed["errors"]).strip(),
            ]
            if part
        )
        recoverable_resume_error = codex_session_id(actual_cid) and any(
            phrase in combined_error.lower()
            for phrase in (
                "session not found",
                "thread not found",
                "failed to resume",
                "unable to resume",
                "no rollout found",
                "timeout waiting for response",
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        )
        if result.returncode != 0 and recoverable_resume_error:
            if progress_callback:
                progress_callback("progress", "Codex session was unavailable; starting a fresh session.")
            result, parsed = execute(None)
            combined_error = "\n".join(
                part
                for part in [
                    (result.stderr or "").strip(),
                    "\n".join(parsed["errors"]).strip(),
                ]
                if part
            )

        session_id = parsed["session_id"]
        resolved_cid = make_codex_conversation_id(session_id) if session_id else actual_cid
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )

        if result.returncode == 0 and parsed["final_message"]:
            record_turn_metrics(
                _build_cli_turn_metrics(
                    parsed.get("usage"),
                    parsed.get("wall_s", 0.0),
                    llm_duration_s=parsed.get("llm_s"),
                )
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = combined_error or "Codex CLI did not return a final response."
        return (
            f"⚠️ **Codex CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            resolved_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("codex", exc), actual_cid
    except Exception as e:
        return (
            "❌ **Execution Error**: Failed to run `codex` CLI. "
            f"Install/authenticate Codex or set `CODEX_CLI_PATH`. Details: `{str(e)}`",
            actual_cid,
        )


# Latest Claude account windows seen in CLI ``rate_limit_event`` output, keyed
# by profile id ("" for the CLI's own ~/.claude login). In-memory only, so the
# usage panel is empty until the first Claude run after a server start.
_claude_rate_limits_by_profile: dict[str, dict[str, Any]] = {}
_claude_rate_limits_lock = threading.Lock()


def record_claude_rate_limits(profile_id: Optional[str], snapshot: dict[str, Any]) -> None:
    with _claude_rate_limits_lock:
        _claude_rate_limits_by_profile[profile_id or ""] = snapshot


def get_claude_rate_limits_snapshot(profile_id: Optional[str]) -> Optional[dict[str, Any]]:
    with _claude_rate_limits_lock:
        return _claude_rate_limits_by_profile.get(profile_id or "")


def run_claude_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    effort: str = "Medium",
    thinking: bool = True,
    progress_callback=None,
    profile_id: Optional[str] = None,
    image_paths: Optional[List[str]] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"claude:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    effort_display, _ = normalize_claude_effort(effort, model_ui_name)
    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )

    def execute(run_conversation_id: Optional[str]):
        stream_result = {"session_id": None, "final_message": "", "errors": [], "usage": None}

        def capture_claude_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_claude_stream_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["final_message"] = parsed_line["final_message"]
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])
            if parsed_line["rate_limits"]:
                record_claude_rate_limits(profile_id, parsed_line["rate_limits"])
            if parsed_line.get("usage"):
                stream_result["usage"] = parsed_line["usage"]

        media_dirs = _collect_media_dirs(image_paths, exclude_dir=cwd_path)
        cmd = build_claude_command(
            claude_path=resolve_claude_executable(),
            prompt=message_with_context,
            model_name=model_ui_name,
            effort=effort_display,
            target=target,
            conversation_id=run_conversation_id,
            **({"add_dirs": media_dirs} if media_dirs else {}),
        )
        logging.info(
            "Executing Claude CLI in %s with model=%s effort=%s thinking=%s target=%s resume=%s profile=%s",
            cwd_path,
            model_ui_name,
            effort_display,
            thinking,
            target,
            bool(claude_session_id(run_conversation_id)),
            profile_id,
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_claude_progress_line,
            raw_line_callback=capture_claude_line,
            stdin_text=message_with_context,
            env=build_claude_environment(thinking),
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_claude_stream_json(result.stdout or "")
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": stream_result["final_message"] or parsed["final_message"],
            "errors": stream_result["errors"] or parsed["errors"],
            "usage": parsed.get("usage") or stream_result["usage"],
            "wall_s": wall_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(
            part
            for part in [
                (result.stderr or "").strip(),
                "\n".join(parsed["errors"]).strip(),
            ]
            if part
        )
        recoverable_resume_error = claude_session_id(actual_cid) and any(
            phrase in combined_error.lower()
            for phrase in (
                "session not found",
                "no conversation found",
                "failed to resume",
                "unable to resume",
                "timeout waiting for response",
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        )
        if result.returncode != 0 and recoverable_resume_error:
            if progress_callback:
                progress_callback("progress", "Claude session was unavailable; starting a fresh session.")
            result, parsed = execute(None)
            combined_error = "\n".join(
                part
                for part in [
                    (result.stderr or "").strip(),
                    "\n".join(parsed["errors"]).strip(),
                ]
                if part
            )

        session_id = parsed["session_id"]
        resolved_cid = make_claude_conversation_id(session_id) if session_id else actual_cid
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )

        if result.returncode == 0 and parsed["final_message"] and not parsed["errors"]:
            record_turn_metrics(
                _build_cli_turn_metrics(parsed.get("usage"), parsed.get("wall_s", 0.0))
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = combined_error or "Claude CLI did not return a final response."
        return (
            f"⚠️ **Claude CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            resolved_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("claude", exc), actual_cid
    except Exception as e:
        return (
            "❌ **Execution Error**: Failed to run `claude` CLI. "
            f"Install/authenticate Claude Code or set `CLAUDE_CLI_PATH`. Details: `{str(e)}`",
            actual_cid,
        )


def run_kimi_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    progress_callback=None,
    profile_id: Optional[str] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"kimi:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )

    def execute(run_conversation_id: Optional[str]):
        stream_result = {"session_id": None, "parts": [], "errors": []}

        def capture_kimi_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_kimi_stream_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["parts"].append(parsed_line["final_message"])
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])

        cmd = build_kimi_command(
            kimi_path=resolve_kimi_executable(),
            prompt=message_with_context,
            model_name=model_ui_name,
            target=target,
            conversation_id=run_conversation_id,
        )
        logging.info(
            "Executing Kimi Code CLI in %s with model=%s target=%s resume=%s",
            cwd_path,
            model_ui_name,
            target,
            bool(kimi_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_kimi_progress_line,
            raw_line_callback=capture_kimi_line,
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_kimi_stream_json(result.stdout or "")
        streamed_message = "\n".join(stream_result["parts"])
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": streamed_message or parsed["final_message"],
            "errors": stream_result["errors"] or parsed["errors"],
            "usage": parsed.get("usage"),
            "wall_s": wall_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(
            part
            for part in [
                (result.stderr or "").strip(),
                "\n".join(parsed["errors"]).strip(),
            ]
            if part
        )
        recoverable_resume_error = kimi_session_id(actual_cid) and any(
            phrase in combined_error.lower()
            for phrase in (
                "session not found",
                "failed to resume",
                "unable to resume",
                "no session found",
                "timeout waiting for response",
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        )
        if result.returncode != 0 and recoverable_resume_error:
            if progress_callback:
                progress_callback(
                    "progress",
                    "Kimi session was unavailable; starting a fresh session.",
                )
            result, parsed = execute(None)
            combined_error = "\n".join(
                part
                for part in [
                    (result.stderr or "").strip(),
                    "\n".join(parsed["errors"]).strip(),
                ]
                if part
            )

        session_id = parsed["session_id"]
        resolved_cid = make_kimi_conversation_id(session_id) if session_id else actual_cid
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )

        if result.returncode == 0 and parsed["final_message"] and not parsed["errors"]:
            record_turn_metrics(
                _build_cli_turn_metrics(parsed.get("usage"), parsed.get("wall_s", 0.0))
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = combined_error or "Kimi Code CLI did not return a final response."
        return (
            f"⚠️ **Kimi Code CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            resolved_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("kimi", exc), actual_cid
    except Exception as e:
        return (
            "❌ **Execution Error**: Failed to run `kimi` CLI. "
            f"Install/authenticate Kimi Code or set `KIMI_CLI_PATH`. Details: `{str(e)}`",
            actual_cid,
        )


def run_grok_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    effort: str = "Medium",
    progress_callback=None,
    profile_id: Optional[str] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"xai:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )

    def execute(run_conversation_id: Optional[str]):
        stream_result = {"session_id": None, "parts": [], "errors": []}

        def capture_grok_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_grok_streaming_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["parts"].append(parsed_line["final_message"])
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])

        cmd = build_grok_command(
            grok_path=resolve_grok_executable(),
            prompt=message_with_context,
            model_name=model_ui_name,
            effort=effort,
            target=target,
            conversation_id=run_conversation_id,
            cwd_path=cwd_path,
        )
        logging.info(
            "Executing Grok Build CLI in %s with model=%s effort=%s target=%s resume=%s",
            cwd_path,
            model_ui_name,
            effort,
            target,
            bool(grok_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_grok_progress_line,
            raw_line_callback=capture_grok_line,
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_grok_streaming_json(result.stdout or "")
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": "".join(stream_result["parts"]) or parsed["final_message"],
            "errors": stream_result["errors"] or parsed["errors"],
            "usage": parsed.get("usage"),
            "wall_s": wall_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(
            part
            for part in [
                (result.stderr or "").strip(),
                "\n".join(parsed["errors"]).strip(),
            ]
            if part
        )
        recoverable_resume_error = grok_session_id(actual_cid) and any(
            phrase in combined_error.lower()
            for phrase in (
                "session does not exist",
                "session not found",
                "failed to resume",
                "unable to resume",
                "timeout waiting for response",
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        )
        if result.returncode != 0 and recoverable_resume_error:
            if progress_callback:
                progress_callback(
                    "progress",
                    "Grok session was unavailable; starting a fresh session.",
                )
            result, parsed = execute(None)
            combined_error = "\n".join(
                part
                for part in [
                    (result.stderr or "").strip(),
                    "\n".join(parsed["errors"]).strip(),
                ]
                if part
            )

        session_id = parsed["session_id"]
        resolved_cid = make_grok_conversation_id(session_id) if session_id else actual_cid
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )

        if result.returncode == 0 and parsed["final_message"] and not parsed["errors"]:
            record_turn_metrics(
                _build_cli_turn_metrics(parsed.get("usage"), parsed.get("wall_s", 0.0))
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = combined_error or "Grok Build CLI did not return a final response."
        return (
            f"⚠️ **Grok CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            resolved_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("grok", exc), actual_cid
    except Exception as e:
        return (
            "❌ **Execution Error**: Failed to run `grok` CLI. "
            f"Install/authenticate Grok Build or set `GROK_CLI_PATH`. Details: `{str(e)}`",
            actual_cid,
        )


def run_muse_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    effort: str = "Medium",
    progress_callback=None,
    profile_id: Optional[str] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"muse:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )

    def execute(run_conversation_id: Optional[str]):
        stream_result = {"session_id": None, "parts": [], "errors": []}

        def capture_muse_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_muse_streaming_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["parts"].append(parsed_line["final_message"])
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])

        cmd = build_muse_command(
            muse_path=resolve_muse_executable(),
            prompt=message_with_context,
            model_name=model_ui_name,
            effort=effort,
            target=target,
            conversation_id=run_conversation_id,
            cwd_path=cwd_path,
        )
        logging.info(
            "Executing Meta Muse Code CLI in %s with model=%s effort=%s target=%s resume=%s",
            cwd_path,
            model_ui_name,
            effort,
            target,
            bool(muse_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_muse_progress_line,
            raw_line_callback=capture_muse_line,
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_muse_streaming_json(result.stdout or "")
        combined_errors = list(stream_result["errors"])
        for err_item in parsed["errors"]:
            if err_item not in combined_errors:
                combined_errors.append(err_item)
        return result, {
            "session_id": parsed["session_id"] or stream_result["session_id"],
            "final_message": parsed["final_message"] or (
                "" if combined_errors else "".join(stream_result["parts"])
            ),
            "errors": combined_errors,
            "stop_reason": parsed.get("stop_reason"),
            "usage": parsed.get("usage"),
            "wall_s": wall_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(
            part
            for part in [
                (result.stderr or "").strip(),
                "\n".join(parsed["errors"]).strip(),
            ]
            if part
        )
        recoverable_resume_error = muse_session_id(actual_cid) and any(
            phrase in combined_error.lower()
            for phrase in (
                "session does not exist",
                "session not found",
                "failed to resume",
                "unable to resume",
                "timeout waiting for response",
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        )
        if result.returncode != 0 and recoverable_resume_error:
            if progress_callback:
                progress_callback(
                    "progress",
                    "Muse session was unavailable; starting a fresh session.",
                )
            result, parsed = execute(None)
            combined_error = "\n".join(
                part
                for part in [
                    (result.stderr or "").strip(),
                    "\n".join(parsed["errors"]).strip(),
                ]
                if part
            )

        has_valid_muse_reply = (
            result.returncode == 0
            and bool((parsed.get("final_message") or "").strip())
            and not parsed["errors"]
            and str(parsed.get("stop_reason") or "").strip().lower() != "error"
            and not is_execution_failure(parsed["final_message"])
        )

        if has_valid_muse_reply:
            session_id = parsed["session_id"]
            resolved_cid = make_muse_conversation_id(session_id) if session_id else actual_cid
            if resolved_cid != conversation_id:
                convo_id_mapping[mapping_key] = resolved_cid
            _bind_local_affinity_key(
                resolved_cid,
                _resolve_local_affinity_key(actual_cid, conversation_id),
            )
            record_turn_metrics(
                _build_cli_turn_metrics(parsed.get("usage"), parsed.get("wall_s", 0.0))
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = (
            combined_error
            or (parsed.get("final_message") or "").strip()
            or "Meta Muse Code CLI did not return a final response."
        )
        return (
            f"⚠️ **Muse CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            actual_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("muse", exc), actual_cid
    except Exception as e:
        return (
            "❌ **Execution Error**: Failed to run `muse` CLI. "
            f"Install/authenticate Meta Muse Code or set `MUSE_CLI_PATH`. Details: `{str(e)}`",
            actual_cid,
        )


def run_deepseek_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    progress_callback=None,
    profile_id: Optional[str] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"deepseek:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )

    def execute(run_conversation_id: Optional[str]):
        stream_result = {"session_id": None, "parts": [], "errors": []}

        def capture_deepseek_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_deepseek_stream_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["parts"].append(parsed_line["final_message"])
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])

        cmd = build_deepseek_command(
            deepseek_path=resolve_deepseek_executable(),
            prompt=message_with_context,
            model_name=model_ui_name,
            target=target,
            conversation_id=run_conversation_id,
            cwd_path=cwd_path,
        )
        logging.info(
            "Executing DeepSeek Code CLI in %s with model=%s target=%s resume=%s",
            cwd_path,
            model_ui_name,
            target,
            bool(deepseek_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_deepseek_progress_line,
            raw_line_callback=capture_deepseek_line,
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_deepseek_stream_json(result.stdout or "")
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": "\n".join(stream_result["parts"]) if stream_result["parts"] else parsed["final_message"],
            "errors": stream_result["errors"] or parsed["errors"],
            "usage": parsed.get("usage"),
            "wall_s": wall_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(
            part
            for part in [
                (result.stderr or "").strip(),
                "\n".join(parsed["errors"]).strip(),
            ]
            if part
        )
        recoverable_resume_error = deepseek_session_id(actual_cid) and any(
            phrase in combined_error.lower()
            for phrase in (
                "session does not exist",
                "session not found",
                "failed to resume",
                "unable to resume",
                "timeout waiting for response",
                "timeout",
                "timed out",
                "deadline exceeded",
            )
        )
        if result.returncode != 0 and recoverable_resume_error:
            if progress_callback:
                progress_callback(
                    "progress",
                    "DeepSeek session was unavailable; starting a fresh session.",
                )
            result, parsed = execute(None)
            combined_error = "\n".join(
                part
                for part in [
                    (result.stderr or "").strip(),
                    "\n".join(parsed["errors"]).strip(),
                ]
                if part
            )

        session_id = parsed["session_id"]
        resolved_cid = make_deepseek_conversation_id(session_id) if session_id else actual_cid
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )

        if result.returncode == 0 and parsed["final_message"] and not parsed["errors"]:
            record_turn_metrics(
                _build_cli_turn_metrics(parsed.get("usage"), parsed.get("wall_s", 0.0))
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = combined_error or "DeepSeek Code CLI did not return a final response."
        return (
            f"⚠️ **DeepSeek CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            resolved_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("deepseek", exc), actual_cid
    except Exception as e:
        return (
            "❌ **Execution Error**: Failed to run `deepseek` CLI. "
            f"Install/authenticate DeepSeek Code or set `DEEPSEEK_CLI_PATH`. Details: `{str(e)}`",
            actual_cid,
        )


def run_zai_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    progress_callback=None,
    profile_id: Optional[str] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    mapping_key = f"zai:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)
    message_with_context = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\nUser message:\n{message}"
    )

    def execute(run_conversation_id: Optional[str]):
        streamed = {"session_id": None, "parts": [], "errors": []}

        def capture(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_zai_stream_json(line)
            if parsed_line["session_id"]:
                streamed["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                streamed["parts"].append(parsed_line["final_message"])
            streamed["errors"].extend(parsed_line["errors"])

        cmd = build_zai_command(
            resolve_zai_executable(), message_with_context, model_ui_name,
            target, run_conversation_id,
        )
        logging.info(
            "Executing Z.ai GLM through OpenCode in %s with model=%s resume=%s",
            cwd_path, model_ui_name, bool(zai_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd, cwd_path, timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_zai_progress_line,
            raw_line_callback=capture,
            profile_id=profile_id,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_zai_stream_json(result.stdout or "")
        return result, {
            "session_id": streamed["session_id"] or parsed["session_id"],
            "final_message": "".join(streamed["parts"]) or parsed["final_message"],
            "errors": streamed["errors"] or parsed["errors"],
            "usage": parsed.get("usage"),
            "wall_s": wall_s,
        }

    try:
        result, parsed = execute(actual_cid)
        combined_error = "\n".join(filter(None, [
            (result.stderr or "").strip(), "\n".join(parsed["errors"]).strip(),
        ]))
        recoverable_resume_error = zai_session_id(actual_cid) and (
            result.returncode != 0 or not parsed["final_message"]
        )
        if recoverable_resume_error:
            if progress_callback:
                progress_callback("progress", "Z.ai session was unavailable; starting a fresh session.")
            result, parsed = execute(None)
            combined_error = "\n".join(filter(None, [
                (result.stderr or "").strip(), "\n".join(parsed["errors"]).strip(),
            ]))
        session_id = parsed["session_id"]
        resolved_cid = make_zai_conversation_id(session_id) if session_id else actual_cid
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )
        if result.returncode == 0 and parsed["final_message"] and not parsed["errors"]:
            record_turn_metrics(
                _build_cli_turn_metrics(parsed.get("usage"), parsed.get("wall_s", 0.0))
            )
            return parsed["final_message"].strip(), resolved_cid
        error_message = combined_error or "OpenCode did not return a Z.ai GLM response."
        return (
            f"⚠️ **Z.ai GLM CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```", resolved_cid,
        )
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message("zai", exc), actual_cid
    except Exception as exc:
        return (
            "❌ **Execution Error**: Failed to run Z.ai GLM through `opencode`. "
            "Install OpenCode and run `opencode auth login`, then select Z.AI Coding Plan. "
            f"Details: `{str(exc)}`", actual_cid,
        )


PROVIDER_FAILOVER_ORDER = ["agy", "claude", "codex", "kimi", "zai", "xai", "muse", "deepseek"]

DEFAULT_PROVIDER_MODELS = {
    "agy": "Gemini 4 Argon (High)",
    "claude": "Opus 5.5",
    "codex": "6.1 Sol",
    "kimi": "Kimi K3",
    "zai": "GLM 5.2",
    "xai": "Grok 4.5",
    "muse": "Muse Spark 1.2",
    "deepseek": "DeepSeek Pro 0813",
}


def is_provider_available(prov: str) -> bool:
    try:
        if prov == "agy":
            path = resolve_managed_cli_executable("agy") or shutil.which("agy")
            return bool(path and os.path.isfile(path))
        elif prov == "codex":
            return bool(resolve_codex_executable())
        elif prov == "claude":
            return bool(resolve_claude_executable())
        elif prov == "kimi":
            return bool(resolve_kimi_executable())
        elif prov == "xai":
            return bool(resolve_grok_executable())
        elif prov == "muse":
            return bool(resolve_muse_executable())
        elif prov == "deepseek":
            return bool(resolve_deepseek_executable())
        elif prov == "zai":
            return bool(resolve_zai_executable())
    except Exception:
        return False
    return False


def _hydrate_in_memory_chat_if_needed(actual_cid: str, original_cid: str = "") -> list:
    """Ensure in_memory_chats[actual_cid] is populated from canonical storage before rotation."""
    with in_memory_chats_lock:
        if actual_cid and actual_cid in in_memory_chats:
            return list(in_memory_chats[actual_cid])
        if original_cid and original_cid in in_memory_chats:
            seeded = list(in_memory_chats[original_cid])
            if actual_cid:
                in_memory_chats[actual_cid] = list(seeded)
            return seeded
    record = (
        (get_canonical_conversation(actual_cid) if actual_cid else None)
        or (
            get_canonical_conversation(original_cid)
            if original_cid and original_cid != actual_cid
            else None
        )
    )
    prior = list((record or {}).get("messages", []))
    if prior and actual_cid:
        with in_memory_chats_lock:
            if actual_cid not in in_memory_chats:
                in_memory_chats[actual_cid] = list(prior)
    return prior


def _build_local_prompt_with_history(
    project_id: str,
    cwd_path: str,
    message: str,
    actual_cid: str,
    original_cid: str,
    *,
    max_chars: int = 24000,
) -> str:
    prior = _hydrate_in_memory_chat_if_needed(actual_cid, original_cid)

    # Drop synthetic error/cancelled assistant bubbles together with their paired
    # user prompt so failed turns (such as prior `max-tokens` CLI errors) never
    # poison recovered local harness sessions.
    cleaned_entries: list[str] = []
    pending_user: Optional[str] = None
    for item in prior or ():
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role == "user":
            if isinstance(content, str) and content.strip():
                pending_user = content.strip()
            else:
                pending_user = None
        elif role == "assistant":
            clean_assistant = _sanitize_local_assistant_history_content(content)
            if clean_assistant is None:
                pending_user = None
                continue
            if pending_user is not None:
                cleaned_entries.append(f"[User]: {pending_user}")
                pending_user = None
            cleaned_entries.append(f"[Assistant]: {clean_assistant}")

    selected_lines: list[str] = []
    total_chars = 0
    if max_chars > 0:
        for entry in reversed(cleaned_entries[-20:]):
            if total_chars + len(entry) > max_chars and selected_lines:
                break
            selected_lines.append(entry)
            total_chars += len(entry)
        selected_lines.reverse()

    history_block = ""
    if selected_lines:
        history_block = (
            "[Previous Conversation History]\n"
            + "\n\n".join(selected_lines)
            + "\n[End of Previous Conversation History]\n\n"
        )
    return (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"{history_block}"
        f"User message:\n{message}"
    )


_build_qwen_prompt_with_history = _build_local_prompt_with_history


def _make_throttled_progress_classifier(
    classifier_fn,
    throttled_messages: set[str],
    interval_seconds: float = 5.0,
):
    last_stream_progress = None

    def classify(source: str, line: str):
        nonlocal last_stream_progress
        event = classifier_fn(source, line)
        if event and event["message"] in throttled_messages:
            now = time.monotonic()
            if last_stream_progress is not None and now - last_stream_progress < interval_seconds:
                return None
            last_stream_progress = now
        return event

    return classify


def _combine_cli_errors(stderr_text: str, parsed_errors: list[str]) -> str:
    return "\n".join(
        part
        for part in [
            (stderr_text or "").strip(),
            "\n".join(parsed_errors).strip(),
        ]
        if part
    )


LOCAL_ENDPOINT_DGX1214 = "dgx1214"
LOCAL_ENDPOINT_VELTRAQWEN4 = VELTRAQWEN4_LOCAL_ENDPOINT_ID
LOCAL_ENDPOINT_OCC4B = OCC4B_LOCAL_ENDPOINT_ID
DGX1214_UNAVAILABLE_MESSAGE = (
    "DGX 1214 local endpoint is unavailable; check the DGX model server and SSH tunnel."
)
VELTRAQWEN4_UNAVAILABLE_MESSAGE = (
    "Veltra Qwen4 local endpoint is disabled or misconfigured; check "
    "KOOKAI_VELTRAQWEN4_ENABLED and KOOKAI_VELTRAQWEN4_URL and start the Veltra server."
)
OCC4B_UNAVAILABLE_MESSAGE = (
    "OCC-4B local endpoint is disabled or misconfigured; check "
    "KOOKAI_OCC4B_ENABLED and KOOKAI_OCC4B_URL and start the OCC-4B llama-server."
)


def local_model_endpoint(model: dict) -> str:
    """Return the local endpoint id for a catalog model ("primary", "dgx1214", "veltraqwen4" or "occ4b")."""
    return str((model or {}).get("local_endpoint") or "primary").strip().lower()


def resolve_local_connection(model: dict) -> tuple[str, str]:
    """Resolve the (base_url, api_key) pair for a local model's endpoint.

    Models from the primary inference server use KOOKAI_LOCAL_LLM_*; DGX 1214
    models are reachable only through the SSH tunnel owned by dgx1214_backend;
    Veltra Qwen4 models use KOOKAI_VELTRAQWEN4_* (loopback OpenAI API);
    OCC-4B models use KOOKAI_OCC4B_* (loopback llama-server OpenAI API).
    """
    endpoint = local_model_endpoint(model)
    if endpoint == LOCAL_ENDPOINT_DGX1214:
        conn = dgx1214_connection(wait_seconds=5.0)
        if not conn:
            raise RuntimeError(DGX1214_UNAVAILABLE_MESSAGE)
        return conn
    if endpoint == LOCAL_ENDPOINT_VELTRAQWEN4:
        try:
            return (veltraqwen4_base_url(), veltraqwen4_api_key())
        except ValueError as exc:
            raise RuntimeError(f"{VELTRAQWEN4_UNAVAILABLE_MESSAGE} ({exc})") from exc
    if endpoint == LOCAL_ENDPOINT_OCC4B:
        try:
            return (occ4b_base_url(), occ4b_api_key())
        except ValueError as exc:
            raise RuntimeError(f"{OCC4B_UNAVAILABLE_MESSAGE} ({exc})") from exc
    return (
        local_llm_base_url(),
        os.environ.get("KOOKAI_LOCAL_LLM_API_KEY", "").strip(),
    )


class _DshDegenerateMaxTokensError(RuntimeError):
    """Internal signal that a fresh DSH turn hit a degenerate `max-tokens` repetition loop."""

    def __init__(self, resolved_cid: str):
        super().__init__("DeepSeek Harness hit max-tokens repetition loop")
        self.resolved_cid = resolved_cid


DSH_MAX_TOKENS_TRUNCATION_NOTE = (
    "\n\n*(Note: Response reached the local model's per-turn token limit; "
    "send a follow-up message to continue.)*"
)


def _run_local_harness_session(
    *,
    cli_id: str,
    cli_label: str,
    message: str,
    raw_model_id: str,
    project_id: str,
    cwd_path: str,
    conversation_id: str,
    actual_cid: str,
    mapping_key: str,
    get_session_id,
    make_conversation_id,
    recoverable_phrases: tuple[str, ...],
    fresh_session_notice: str,
    execute_fn,
    progress_callback=None,
    history_max_chars: int = 24000,
    allow_direct_fallback_on_degenerate_max_tokens: bool = False,
):
    base_prompt = (
        f"Selected project/workspace: {project_id}\n"
        f"Workspace directory: {cwd_path}\n\n"
        f"User message:\n{message}"
    )
    try:
        resumed_existing = bool(get_session_id(actual_cid))
        if resumed_existing:
            _hydrate_in_memory_chat_if_needed(actual_cid, conversation_id)
            result, parsed = execute_fn(actual_cid, base_prompt)
        else:
            prompt_with_history = _build_local_prompt_with_history(
                project_id,
                cwd_path,
                message,
                actual_cid,
                conversation_id,
                max_chars=history_max_chars,
            )
            result, parsed = execute_fn(None, prompt_with_history)

        combined_error = _combine_cli_errors(result.stderr or "", parsed["errors"])
        hit_dsh_max_tokens = (
            cli_id == "dsh"
            and result.returncode != 0
            and is_dsh_max_tokens_result(parsed, result.stderr or "")
        )
        recoverable_resume_error = resumed_existing and (
            (
                (result.returncode != 0 or not parsed["final_message"])
                and any(phrase in combined_error.lower() for phrase in recoverable_phrases)
            )
            or hit_dsh_max_tokens
        )
        if recoverable_resume_error:
            if progress_callback:
                notice = (
                    "DeepSeek Harness session hit token limit; retrying in a fresh session..."
                    if hit_dsh_max_tokens
                    else fresh_session_notice
                )
                progress_callback("progress", notice)
            prompt_with_history = _build_local_prompt_with_history(
                project_id,
                cwd_path,
                message,
                actual_cid,
                conversation_id,
                max_chars=history_max_chars,
            )
            result, parsed = execute_fn(None, prompt_with_history)
            combined_error = _combine_cli_errors(result.stderr or "", parsed["errors"])
            hit_dsh_max_tokens = (
                cli_id == "dsh"
                and result.returncode != 0
                and is_dsh_max_tokens_result(parsed, result.stderr or "")
            )

        if hit_dsh_max_tokens:
            # DSH commits the max-tokens output directly into its durable session log,
            # which poisons future resumes with truncated/repeated text and exhausts
            # small 32K context windows. Rotate to a clean non-DSH local ID so the
            # next turn starts a fresh DSH session from KookAI's canonical history.
            seeded_prior = _hydrate_in_memory_chat_if_needed(actual_cid, conversation_id)
            rotated_cid = (
                conversation_id
                if (conversation_id and not get_session_id(conversation_id))
                else ("local_" + uuid.uuid4().hex)
            )
            if rotated_cid != actual_cid:
                with in_memory_chats_lock:
                    existing = in_memory_chats.pop(actual_cid, None)
                    base_history = existing if existing is not None else seeded_prior
                    if base_history and rotated_cid not in in_memory_chats:
                        in_memory_chats[rotated_cid] = list(base_history)
            convo_id_mapping[mapping_key] = rotated_cid
            _bind_local_affinity_key(
                rotated_cid,
                _resolve_local_affinity_key(actual_cid, conversation_id),
            )
            final_text = (parsed.get("final_message") or "").strip()
            if final_text and not is_degenerate_repetition(final_text):
                record_turn_metrics(
                    _build_cli_turn_metrics(
                        parsed.get("usage"),
                        parsed.get("wall_s", 0.0),
                        llm_duration_s=parsed.get("llm_s"),
                    )
                )
                return final_text + DSH_MAX_TOKENS_TRUNCATION_NOTE, rotated_cid
            if allow_direct_fallback_on_degenerate_max_tokens:
                raise _DshDegenerateMaxTokensError(rotated_cid)
            combined_error = (
                "max-tokens: Local model hit the per-turn output token limit "
                "(repetition loop or context window full). Shorten the prompt or start a new chat."
            )
            return (
                f"⚠️ **{cli_label} CLI Error (Exit Code {result.returncode})**\n\n"
                f"```\n{combined_error}\n```",
                rotated_cid,
            )

        session_id = parsed["session_id"]
        resolved_cid = (
            make_conversation_id(session_id)
            if session_id
            else (actual_cid or "local_" + uuid.uuid4().hex)
        )
        if resolved_cid != conversation_id:
            convo_id_mapping[mapping_key] = resolved_cid
        _bind_local_affinity_key(
            resolved_cid,
            _resolve_local_affinity_key(actual_cid, conversation_id),
        )

        if result.returncode == 0 and parsed["final_message"] and not parsed["errors"]:
            record_turn_metrics(
                _build_cli_turn_metrics(
                    parsed.get("usage"),
                    parsed.get("wall_s", 0.0),
                    llm_duration_s=parsed.get("llm_s"),
                )
            )
            return parsed["final_message"].strip(), resolved_cid

        error_message = combined_error or f"{cli_label} CLI did not return a final response."
        return (
            f"⚠️ **{cli_label} CLI Error (Exit Code {result.returncode})**\n\n"
            f"```\n{error_message}\n```",
            resolved_cid,
        )
    except (AgentCommandCancelled, _DshDegenerateMaxTokensError):
        raise
    except subprocess.TimeoutExpired as exc:
        return cli_timeout_message(cli_id, exc), actual_cid
    except Exception as exc:
        return (
            f"❌ **Execution Error**: Failed to run {cli_label} CLI for local model `{raw_model_id}`. "
            f"Details: `{str(exc)}`",
            actual_cid,
        )


def run_qwen_local_cli(
    message: str,
    model: dict,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    thinking: bool = False,
    progress_callback=None,
    cancel_event=None,
    image_paths: Optional[List[str]] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    raw_model_id = model["cli_model"].removeprefix("local/")
    url, api_key = resolve_local_connection(model)
    mapping_key = f"local:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)

    def execute(run_conversation_id: Optional[str], prompt_text: str):
        stream_result = {"session_id": None, "final_message": "", "errors": [], "usage": None}
        classify_progress = _make_throttled_progress_classifier(
            classify_qwen_progress_line,
            {"Qwen Code is thinking...", "Qwen Code is generating a response..."},
        )

        def capture_qwen_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_qwen_stream_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["final_message"] = parsed_line["final_message"]
            if parsed_line["errors"]:
                stream_result["errors"].extend(parsed_line["errors"])
            if parsed_line.get("usage"):
                stream_result["usage"] = parsed_line["usage"]

        media_dirs = _collect_media_dirs(image_paths, exclude_dir=cwd_path)
        cmd = build_qwen_command(
            resolve_qwen_executable(),
            prompt_text,
            raw_model_id,
            url,
            target=target,
            conversation_id=run_conversation_id,
            **({"add_dirs": media_dirs} if media_dirs else {}),
        )
        env = build_qwen_environment(url, raw_model_id, api_key=api_key)
        logging.info(
            "Executing Qwen Code CLI in %s for local model=%s target=%s resume=%s",
            cwd_path,
            raw_model_id,
            target,
            bool(qwen_session_id(run_conversation_id)),
        )
        thinking_control = thinking if model.get("capabilities", {}).get("thinking") else None
        exec_t0 = time.monotonic()
        with qwen_generation_environment(env, cwd_path, raw_model_id, thinking_control) as scoped_env:
            result = run_agent_command(
                cmd,
                cwd_path,
                timeout=AGY_CLI_TIMEOUT,
                progress_callback=progress_callback,
                progress_line_classifier=classify_progress,
                raw_line_callback=capture_qwen_line,
                stdin_text=prompt_text,
                env=scoped_env,
                cancel_event=cancel_event,
            )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_qwen_stream_json(result.stdout or "")
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": parsed["final_message"] or stream_result["final_message"],
            "errors": parsed["errors"] or stream_result["errors"],
            "usage": parsed.get("usage") or stream_result["usage"],
            "wall_s": wall_s,
        }

    return _run_local_harness_session(
        cli_id="qwen",
        cli_label="Qwen Code",
        message=message,
        raw_model_id=raw_model_id,
        project_id=project_id,
        cwd_path=cwd_path,
        conversation_id=conversation_id,
        actual_cid=actual_cid,
        mapping_key=mapping_key,
        get_session_id=qwen_session_id,
        make_conversation_id=make_qwen_conversation_id,
        recoverable_phrases=(
            "session not found",
            "no session",
            "conversation not found",
            "failed to resume",
            "unable to resume",
            "invalid session",
            "enoent",
        ),
        fresh_session_notice="Qwen Code session was unavailable; starting a fresh session.",
        execute_fn=execute,
        progress_callback=progress_callback,
    )


def run_dsh_local_cli(
    message: str,
    model: dict,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    thinking: bool = False,
    image_paths: Optional[List[str]] = None,
    progress_callback=None,
    cancel_event=None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    raw_model_id = model["cli_model"].removeprefix("local/")
    url, api_key = resolve_local_connection(model)
    endpoint = local_model_endpoint(model)
    mapping_key = f"local:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)

    stream_init = {
        "session_id": None,
        "final_message": "",
        "stop_reason": None,
        "errors": [],
        "out_tokens": 0,
        "in_tokens": 0,
        "saw_in": False,
    }

    def execute(run_conversation_id: Optional[str], prompt_text: str):
        stream_result = dict(stream_init, errors=[])
        step_timing = {"step_t0": None, "llm_done": None, "llm_s": 0.0}
        classify_progress = _make_throttled_progress_classifier(
            classify_dsh_progress_line,
            {
                "DeepSeek Harness is thinking...",
                "DeepSeek Harness is generating a response...",
            },
        )

        def capture_dsh_line(source: str, line: str):
            if source != "stdout":
                return
            now_ts = time.monotonic()
            try:
                raw_ev = json.loads(line.strip())
            except Exception:
                raw_ev = None
            if isinstance(raw_ev, dict):
                ev_type = raw_ev.get("type")
                phase = raw_ev.get("phase")
                if ev_type == "status" and phase == "step_start":
                    step_timing["step_t0"] = now_ts
                    step_timing["llm_done"] = None
                elif ev_type in {"thinking", "text"}:
                    step_timing["llm_done"] = now_ts
                elif ev_type == "tool_call" and step_timing["llm_done"] is None:
                    step_timing["llm_done"] = now_ts
                elif ev_type == "status" and phase == "step_end":
                    if step_timing["step_t0"] is not None:
                        end_ref = step_timing["llm_done"] if step_timing["llm_done"] is not None else now_ts
                        step_timing["llm_s"] += max(0.0, end_ref - step_timing["step_t0"])
                    step_timing["step_t0"] = None
                    step_timing["llm_done"] = None
            parsed_line = parse_dsh_stream_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["final_message"] = parsed_line["final_message"]
            if parsed_line.get("stop_reason"):
                stream_result["stop_reason"] = parsed_line["stop_reason"]
            for err in parsed_line["errors"]:
                if err not in stream_result["errors"]:
                    stream_result["errors"].append(err)
            line_usage = parsed_line.get("usage")
            if isinstance(line_usage, dict) and line_usage.get("output_tokens"):
                stream_result["out_tokens"] += line_usage["output_tokens"]
                if line_usage.get("input_tokens") is not None:
                    stream_result["in_tokens"] += line_usage["input_tokens"]
                    stream_result["saw_in"] = True

        dsh_path = resolve_dsh_executable()
        env = build_dsh_environment(url, raw_model_id, api_key=api_key)
        # Per-endpoint DSH profiles only change DSH settings for their own endpoint;
        # the primary endpoint keeps the ambient KOOKAI_DSH_* configuration.
        if endpoint == LOCAL_ENDPOINT_DGX1214:
            settings_env = dgx1214_dsh_env(env)
        elif endpoint == LOCAL_ENDPOINT_VELTRAQWEN4:
            settings_env = veltraqwen4_dsh_env(env)
        elif endpoint == LOCAL_ENDPOINT_OCC4B:
            settings_env = occ4b_dsh_env(env)
        else:
            settings_env = env
        thinking_control = thinking if model.get("capabilities", {}).get("thinking") else None
        raw_vision = model.get("capabilities", {}).get("vision")
        vision_control = raw_vision if isinstance(raw_vision, bool) else None
        logging.info(
            "Executing DeepSeek Harness CLI in %s for local model=%s endpoint=%s target=%s resume=%s",
            cwd_path,
            raw_model_id,
            endpoint,
            target,
            bool(dsh_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        affinity_sid = _resolve_local_affinity_key(
            run_conversation_id, actual_cid, conversation_id
        )
        with dsh_patch_file(
            url,
            raw_model_id,
            thinking=thinking_control,
            vision=vision_control,
            env=settings_env,
            session_id=affinity_sid,
        ) as patch_path:
            media_dirs = [
                os.path.dirname(os.path.abspath(p))
                for p in (image_paths or ())
                if p and os.path.exists(p)
            ]
            cmd = build_dsh_command(
                dsh_path,
                patch_path,
                target=target,
                conversation_id=run_conversation_id,
                add_dirs=media_dirs or None,
            )
            result = run_agent_command(
                cmd,
                cwd_path,
                timeout=AGY_CLI_TIMEOUT,
                progress_callback=progress_callback,
                progress_line_classifier=classify_progress,
                raw_line_callback=capture_dsh_line,
                stdin_text=prompt_text,
                env=env,
                cancel_event=cancel_event,
            )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_dsh_stream_json(result.stdout or "")
        usage = parsed.get("usage")
        if usage is None and stream_result["out_tokens"] > 0:
            usage = {"output_tokens": stream_result["out_tokens"]}
            if stream_result["saw_in"]:
                usage["input_tokens"] = stream_result["in_tokens"]
        llm_s = step_timing["llm_s"] if step_timing["llm_s"] >= 0.005 else wall_s
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": parsed["final_message"] or stream_result["final_message"],
            "stop_reason": parsed.get("stop_reason") or stream_result["stop_reason"],
            "errors": parsed["errors"] or stream_result["errors"],
            "usage": usage,
            "wall_s": wall_s,
            "llm_s": llm_s,
        }

    return _run_local_harness_session(
        cli_id="dsh",
        cli_label="DeepSeek Harness",
        message=message,
        raw_model_id=raw_model_id,
        project_id=project_id,
        cwd_path=cwd_path,
        conversation_id=conversation_id,
        actual_cid=actual_cid,
        mapping_key=mapping_key,
        get_session_id=dsh_session_id,
        make_conversation_id=make_dsh_conversation_id,
        recoverable_phrases=(
            "does not exist",
            "session not found",
            "was recorded in",
            "cannot be adopted",
            "is live in this process",
            "must not be blank",
            "agent-instructions",
        ),
        fresh_session_notice="DeepSeek Harness session was unavailable; starting a fresh session.",
        execute_fn=execute,
        progress_callback=progress_callback,
        history_max_chars=_resolve_local_direct_history_max_chars(endpoint),
        allow_direct_fallback_on_degenerate_max_tokens=(
            endpoint in {LOCAL_ENDPOINT_VELTRAQWEN4, LOCAL_ENDPOINT_OCC4B} and not image_paths
        ),
    )


def run_claude_local_cli(
    message: str,
    model: dict,
    conversation_id: str,
    target: str = "Sandbox",
    workspace: str = "agy",
    thinking: bool = False,
    progress_callback=None,
    cancel_event=None,
    image_paths: Optional[List[str]] = None,
):
    project_id = clean_project_name(workspace or "agy")
    cwd_path = resolve_project_directory(project_id)
    raw_model_id = model["cli_model"].removeprefix("local/")
    url, api_key = resolve_local_connection(model)
    mapping_key = f"local:{project_id}:{conversation_id}"
    actual_cid = convo_id_mapping.get(mapping_key, conversation_id)

    def execute(run_conversation_id: Optional[str], prompt_text: str):
        stream_result = {"session_id": None, "final_message": "", "errors": [], "usage": None}
        classify_progress = _make_throttled_progress_classifier(
            classify_claude_progress_line,
            {"Claude is thinking..."},
        )

        def capture_claude_line(source: str, line: str):
            if source != "stdout":
                return
            parsed_line = parse_claude_stream_json(line)
            if parsed_line["session_id"]:
                stream_result["session_id"] = parsed_line["session_id"]
            if parsed_line["final_message"]:
                stream_result["final_message"] = parsed_line["final_message"]
            for err in parsed_line["errors"]:
                if err not in stream_result["errors"]:
                    stream_result["errors"].append(err)
            if parsed_line.get("usage"):
                stream_result["usage"] = parsed_line["usage"]

        claude_path = resolve_claude_executable()
        media_dirs = _collect_media_dirs(image_paths, exclude_dir=cwd_path)
        cmd = build_local_claude_command(
            claude_path,
            prompt_text,
            raw_model_id,
            target=target,
            conversation_id=run_conversation_id,
            **({"add_dirs": media_dirs} if media_dirs else {}),
        )
        thinking_control = thinking if model.get("capabilities", {}).get("thinking") else None
        env = build_local_claude_environment(
            url,
            raw_model_id,
            api_key=api_key,
            thinking=thinking_control,
        )
        logging.info(
            "Executing Claude Code CLI in %s for local model=%s target=%s resume=%s",
            cwd_path,
            raw_model_id,
            target,
            bool(local_claude_session_id(run_conversation_id)),
        )
        exec_t0 = time.monotonic()
        result = run_agent_command(
            cmd,
            cwd_path,
            timeout=AGY_CLI_TIMEOUT,
            progress_callback=progress_callback,
            progress_line_classifier=classify_progress,
            raw_line_callback=capture_claude_line,
            stdin_text=prompt_text,
            env=env,
            cancel_event=cancel_event,
        )
        wall_s = max(0.0, time.monotonic() - exec_t0)
        parsed = parse_claude_stream_json(result.stdout or "")
        return result, {
            "session_id": stream_result["session_id"] or parsed["session_id"],
            "final_message": parsed["final_message"] or stream_result["final_message"],
            "errors": parsed["errors"] or stream_result["errors"],
            "usage": parsed.get("usage") or stream_result["usage"],
            "wall_s": wall_s,
        }

    return _run_local_harness_session(
        cli_id="claude",
        cli_label="Claude Code",
        message=message,
        raw_model_id=raw_model_id,
        project_id=project_id,
        cwd_path=cwd_path,
        conversation_id=conversation_id,
        actual_cid=actual_cid,
        mapping_key=mapping_key,
        get_session_id=local_claude_session_id,
        make_conversation_id=make_local_claude_conversation_id,
        recoverable_phrases=(
            "session not found",
            "no conversation found",
            "failed to resume",
            "unable to resume",
            "invalid session",
        ),
        fresh_session_notice="Claude Code session was unavailable; starting a fresh session.",
        execute_fn=execute,
        progress_callback=progress_callback,
    )


DEFAULT_LOCAL_DIRECT_HISTORY_CHARS = 24000
DEFAULT_VELTRAQWEN4_HISTORY_CHARS = 12000
DEFAULT_OCC4B_HISTORY_CHARS = 24000
DEFAULT_LOCAL_DIRECT_HISTORY_PAIRS = 10
LOCAL_DIRECT_HISTORY_CACHE_STRIDE_PAIRS = 3

_FAILOVER_NOTICE_PREFIX_RE = re.compile(
    r"^\s*⚠️\s*\*\[Automatic Failover:[^\n]*\]\*\s*",
)
_UPSTREAM_API_ERROR_PREFIX_RE = re.compile(
    r"^\[[A-Za-z0-9 _.-]+ API Error\b",
    re.IGNORECASE,
)


def _resolve_local_direct_history_max_chars(endpoint: str) -> int:
    raw = ""
    if endpoint == LOCAL_ENDPOINT_VELTRAQWEN4:
        raw = str(os.environ.get("KOOKAI_VELTRAQWEN4_HISTORY_CHARS", "") or "").strip()
    elif endpoint == LOCAL_ENDPOINT_OCC4B:
        raw = str(os.environ.get("KOOKAI_OCC4B_HISTORY_CHARS", "") or "").strip()
    if not raw:
        raw = str(os.environ.get("KOOKAI_LOCAL_DIRECT_HISTORY_CHARS", "") or "").strip()
    if endpoint == LOCAL_ENDPOINT_VELTRAQWEN4:
        default_chars = DEFAULT_VELTRAQWEN4_HISTORY_CHARS
    elif endpoint == LOCAL_ENDPOINT_OCC4B:
        default_chars = DEFAULT_OCC4B_HISTORY_CHARS
    else:
        default_chars = DEFAULT_LOCAL_DIRECT_HISTORY_CHARS
    if not raw:
        return default_chars
    try:
        parsed = int(raw)
    except ValueError:
        return default_chars
    if parsed == 0:
        return 0
    return max(1000, parsed) if parsed > 0 else default_chars


def _sanitize_local_assistant_history_content(content: Any) -> Optional[str]:
    if not isinstance(content, str):
        return None
    cleaned = _FAILOVER_NOTICE_PREFIX_RE.sub("", content).strip()
    if not cleaned:
        return None
    if (
        cleaned.startswith("⏹️ **Prompt cancelled")
        or is_execution_failure(cleaned)
        or _UPSTREAM_API_ERROR_PREFIX_RE.match(cleaned)
    ):
        return None
    return cleaned


def _select_local_direct_history_messages(
    prior: list,
    *,
    max_chars: int,
    max_pairs: int = DEFAULT_LOCAL_DIRECT_HISTORY_PAIRS,
) -> list[dict]:
    """Build clean alternating (user, assistant) history within a char budget.

    Synthetic error/cancelled assistant replies are dropped together with their
    paired user prompt so failed retries do not pollute local chat history or
    break strict user/assistant role alternation. When older turns must be
    trimmed, the start index snaps to a small pair stride so consecutive turns
    share the same prompt prefix and hit the inference server's KV prefix cache.
    """
    if not prior or max_chars <= 0 or max_pairs <= 0:
        return []

    pairs: list[tuple[str, str]] = []
    pending_user: Optional[str] = None
    for item in prior:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        raw_content = item.get("content")
        if role == "user":
            if isinstance(raw_content, str) and raw_content.strip():
                pending_user = raw_content
            else:
                pending_user = None
        elif role == "assistant":
            if pending_user is None:
                continue
            clean_assistant = _sanitize_local_assistant_history_content(raw_content)
            if clean_assistant is None:
                # Drop both the failed/cancelled assistant bubble and its prompt.
                pending_user = None
                continue
            pairs.append((pending_user, clean_assistant))
            pending_user = None

    if not pairs:
        return []

    n_pairs = len(pairs)
    pair_sizes = [len(u) + len(a) for u, a in pairs]
    if n_pairs <= max_pairs and sum(pair_sizes) <= max_chars:
        start_idx = 0
    else:
        min_start = max(0, n_pairs - max_pairs)
        running_chars = sum(pair_sizes[min_start:])
        while min_start < n_pairs and running_chars > max_chars:
            running_chars -= pair_sizes[min_start]
            min_start += 1
        if min_start >= n_pairs:
            # Allow a single moderately oversized recent turn (up to 2x target);
            # complete_local() will still shed it automatically if the server
            # reports context_length_exceeded.
            if pair_sizes[-1] <= max_chars * 2:
                start_idx = n_pairs - 1
            else:
                return []
        elif min_start > 0:
            stride = LOCAL_DIRECT_HISTORY_CACHE_STRIDE_PAIRS
            aligned = ((min_start + stride - 1) // stride) * stride
            start_idx = aligned if aligned < n_pairs else min_start
        else:
            start_idx = 0

    selected: list[dict] = []
    for u_text, a_text in pairs[start_idx:]:
        selected.append({"role": "user", "content": u_text})
        selected.append({"role": "assistant", "content": a_text})
    return selected


def run_local_llm(message, model_name, conversation_id, workspace,
                  thinking=False, image_paths=None, progress_callback=None, cancel_event=None,
                  target="Sandbox"):
    model = resolve_catalog_model(load_runtime_model_catalog(), model_name)
    if not model or model["provider"] != "local":
        raise ValueError("Local model is unavailable. Start it in your inference server and refresh models.")
    # Veltra Qwen4 routes through the local tool harness by default now that
    # veltra-server supports OpenAI tool calling, and falls back to direct chat
    # when KOOKAI_VELTRAQWEN4_HARNESS=none/direct.
    endpoint = local_model_endpoint(model)
    use_local_harness = (
        (endpoint != LOCAL_ENDPOINT_VELTRAQWEN4 or veltraqwen4_use_harness())
        and (endpoint != LOCAL_ENDPOINT_OCC4B or occ4b_use_harness())
    )
    if use_local_harness and should_use_claude_local_harness():
        return run_claude_local_cli(
            message,
            model,
            conversation_id,
            target=target,
            workspace=workspace,
            thinking=thinking,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            **({"image_paths": image_paths} if image_paths else {}),
        )
    if use_local_harness and should_use_dsh_harness():
        try:
            return run_dsh_local_cli(
                message,
                model,
                conversation_id,
                target=target,
                workspace=workspace,
                thinking=thinking,
                image_paths=image_paths,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
        except _DshDegenerateMaxTokensError as exc:
            logging.warning(
                "DSH hit degenerate max-tokens loop on %s (%s); falling back to direct local completion",
                model.get("cli_model"),
                endpoint,
            )
            if progress_callback:
                progress_callback(
                    "progress",
                    "DeepSeek Harness hit a repetition loop; retrying via direct local chat...",
                )
            conversation_id = exc.resolved_cid or conversation_id
    if use_local_harness and should_use_qwen_harness():
        return run_qwen_local_cli(
            message,
            model,
            conversation_id,
            target=target,
            workspace=workspace,
            thinking=thinking,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            **({"image_paths": image_paths} if image_paths else {}),
        )
    user_content: Any = message
    if image_paths:
        if not model.get("capabilities", {}).get("vision"):
            raise ValueError("Local LLM currently supports text chat only; remove image attachments")
        user_content = _build_local_direct_multimodal_content(message, image_paths)
    cid = conversation_id or "local_" + uuid.uuid4().hex
    with in_memory_chats_lock:
        prior = in_memory_chats.get(cid)
        if prior is None:
            record = get_canonical_conversation(cid)
            prior = list((record or {}).get("messages", []))
            in_memory_chats[cid] = list(prior)
        else:
            prior = list(prior)
    history_messages = _select_local_direct_history_messages(
        prior,
        max_chars=_resolve_local_direct_history_max_chars(endpoint),
    )
    messages = [{"role": "system", "content":
                 "You are a local chat assistant. You have no tools or filesystem access. "
                 "Do not claim to read files or execute commands. Workspace: " + workspace}]
    messages.extend(history_messages)
    messages.append({"role": "user", "content": user_content})
    url, api_key = resolve_local_connection(model)
    clear_last_local_metrics()
    try:
        reply = complete_local(
            model,
            messages,
            thinking=thinking,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            base_url=url,
            api_key=api_key,
            session_id=_resolve_local_affinity_key(cid, conversation_id),
        )
    except LocalRequestCancelled as exc:
        raise AgentCommandCancelled(str(exc)) from exc
    record_turn_metrics(get_last_local_metrics())
    return reply, cid


def _invoke_provider_backend(
    prov: str,
    prov_model: str,
    message: str,
    conversation_id: str,
    target: str,
    workspace: str,
    effort: str,
    speed: str,
    thinking: bool,
    image_paths: Optional[List[str]],
    progress_callback,
    profile_id: Optional[str] = None,
    cancel_event=None,
):
    if prov == "local":
        return run_local_llm(message, prov_model, conversation_id, workspace, thinking,
                             image_paths, progress_callback, cancel_event, target=target)
    if not profile_id:
        def_prof = get_default_profile(prov)
        if def_prof:
            profile_id = def_prof.get("id")

    if prov == "codex":
        return run_codex_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            image_paths,
            progress_callback,
            profile_id=profile_id,
        )
    elif prov == "claude":
        return run_claude_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            effort,
            thinking,
            progress_callback,
            profile_id=profile_id,
            **({"image_paths": image_paths} if image_paths else {}),
        )
    elif prov == "kimi":
        return run_kimi_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            progress_callback,
            profile_id=profile_id,
        )
    elif prov == "xai":
        return run_grok_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            effort,
            progress_callback,
            profile_id=profile_id,
        )
    elif prov == "muse":
        return run_muse_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            effort,
            progress_callback,
            profile_id=profile_id,
        )
    elif prov == "deepseek":
        return run_deepseek_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            progress_callback,
            profile_id=profile_id,
        )
    elif prov == "zai":
        return run_zai_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            progress_callback,
            profile_id=profile_id,
        )
    else:
        return run_agy_cli(
            message,
            prov_model,
            conversation_id,
            target,
            workspace,
            progress_callback,
            profile_id=profile_id,
            **({"image_paths": image_paths} if image_paths else {}),
        )


def is_execution_failure(reply_text: Any) -> bool:
    if not isinstance(reply_text, str):
        return True
    clean = reply_text.strip()
    lower = clean.lower()
    if (
        "CLI Error (Exit Code" in clean
        or clean.startswith("❌ **Execution Error**")
        or clean.startswith("⏱️ **Timeout Error**")
        or "⏱️ **Timeout Error**" in clean
        or "Failed to run `" in clean
        or "timeout waiting for response" in lower
        or "timeout error" in lower
        or bool(_UPSTREAM_API_ERROR_PREFIX_RE.match(clean))
        or "please add a billing payment method at https://dev.meta.ai/billing" in lower
        or "meta muse spark 1.2 cli response: hello! i am meta muse spark 1.2" in lower
    ):
        return True
    return False


def run_selected_cli(
    message: str,
    model_ui_name: str,
    conversation_id: str,
    target: str,
    workspace: str,
    provider: Optional[str] = None,
    effort: str = "Medium",
    speed: str = "Standard",
    thinking: bool = True,
    image_paths: Optional[List[str]] = None,
    progress_callback=None,
    cancel_event=None,
    task_id=None,
    profile_id: Optional[str] = None,
):
    if cancel_event is None and task_id:
        cancel_event = chat_task_cancel_events.get(task_id)
    if cancel_event is None and current_task_id_var.get():
        cancel_event = chat_task_cancel_events.get(current_task_id_var.get())

    if cancel_event and cancel_event.is_set():
        raise AgentCommandCancelled("Prompt execution was cancelled by user")

    selected_provider = (provider or "").strip().lower()
    if not selected_provider:
        selected_provider = resolve_provider(None, model_ui_name)
    if selected_provider not in {"agy", "codex", "claude", "kimi", "xai", "muse", "deepseek", "zai", "local"}:
        raise ValueError(f"Unsupported agent provider: {provider}")

    attempted_providers = set()

    # Primary attempt
    primary_failed = False
    primary_error_msg = ""
    primary_resolved_cid = conversation_id
    primary_t0 = time.monotonic()
    primary_elapsed_s = 0.0
    clear_turn_metrics()
    try:
        backend_kwargs = {"cancel_event": cancel_event} if selected_provider == "local" else {}
        if profile_id is not None:
            try:
                import inspect
                sig = inspect.signature(_invoke_provider_backend)
                if "profile_id" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    backend_kwargs["profile_id"] = profile_id
            except Exception:
                pass

        reply, resolved_cid = _invoke_provider_backend(
            selected_provider,
            model_ui_name,
            message,
            conversation_id,
            target,
            workspace,
            effort,
            speed,
            thinking,
            image_paths,
            progress_callback,
            **backend_kwargs,
        )
        primary_elapsed_s = max(0.0, time.monotonic() - primary_t0)
        attempted_providers.add(selected_provider)
        if resolved_cid:
            primary_resolved_cid = resolved_cid
        if not is_execution_failure(reply):
            if selected_provider != "local":
                record_provider_success(selected_provider, primary_elapsed_s)
            return reply, resolved_cid
        else:
            clear_turn_metrics()
            primary_failed = True
            primary_error_msg = reply
            if selected_provider != "local":
                record_provider_failure(
                    selected_provider,
                    primary_error_msg,
                    latency_sec=primary_elapsed_s,
                )
    except AgentCommandCancelled:
        clear_turn_metrics()
        raise
    except Exception as exc:
        primary_elapsed_s = max(0.0, time.monotonic() - primary_t0)
        clear_turn_metrics()
        if cancel_event and cancel_event.is_set():
            raise AgentCommandCancelled("Prompt execution was cancelled by user")
        primary_failed = True
        primary_error_msg = f"❌ **Execution Error**: {str(exc)}"
        attempted_providers.add(selected_provider)
        if selected_provider != "local":
            record_provider_failure(
                selected_provider,
                primary_error_msg,
                latency_sec=primary_elapsed_s,
            )

    if cancel_event and cancel_event.is_set():
        raise AgentCommandCancelled("Prompt execution was cancelled by user")

    if primary_failed and selected_provider == "local":
        return primary_error_msg, conversation_id

    if (
        primary_failed
        and FAILOVER_MAX_PRIMARY_ELAPSED_SECONDS > 0
        and primary_elapsed_s >= FAILOVER_MAX_PRIMARY_ELAPSED_SECONDS
    ):
        logging.warning(
            f"Primary provider '{selected_provider}' failed after {primary_elapsed_s:.1f}s "
            f"(>= {FAILOVER_MAX_PRIMARY_ELAPSED_SECONDS:.0f}s long-run threshold). "
            "Skipping automatic cross-provider failover to avoid replaying a long-running task from scratch."
        )
        return primary_error_msg, primary_resolved_cid or conversation_id

    if primary_failed:
        logging.warning(
            f"Primary provider '{selected_provider}' failed ({primary_error_msg[:200]}). Triggering automatic provider failover..."
        )
        raw_candidates = [
            p for p in PROVIDER_FAILOVER_ORDER if p not in attempted_providers
        ]
        available_candidates: list[str] = []
        for candidate_prov in raw_candidates:
            if not is_provider_available(candidate_prov):
                logging.info(
                    f"Fallback provider '{candidate_prov}' is not installed/available. Skipping."
                )
                continue
            available_candidates.append(candidate_prov)

        failover_candidates = get_prioritized_providers(available_candidates)

        for fallback_prov in failover_candidates:
            if cancel_event and cancel_event.is_set():
                raise AgentCommandCancelled("Prompt execution was cancelled by user")

            fallback_model = DEFAULT_PROVIDER_MODELS.get(
                fallback_prov, "Gemini 4 Argon (High)"
            )

            if progress_callback:
                progress_callback(
                    "warning",
                    f"⚠️ Provider '{selected_provider}' encountered an error. Automatically failing over to '{fallback_prov}' ({fallback_model})...",
                )

            clear_turn_metrics()
            fb_t0 = time.monotonic()
            try:
                fb_reply, fb_cid = _invoke_provider_backend(
                    fallback_prov,
                    fallback_model,
                    message,
                    conversation_id,
                    target,
                    workspace,
                    effort,
                    speed,
                    thinking,
                    image_paths,
                    progress_callback,
                )
                fb_elapsed_s = max(0.0, time.monotonic() - fb_t0)
                attempted_providers.add(fallback_prov)
                if not is_execution_failure(fb_reply):
                    record_provider_success(fallback_prov, fb_elapsed_s)
                    notice = (
                        f"⚠️ *[Automatic Failover: Provider **{selected_provider}** encountered an error or was unavailable. "
                        f"Successfully failed over to **{fallback_prov}** ({fallback_model})]*\n\n"
                    )
                    return notice + fb_reply, fb_cid
                else:
                    clear_turn_metrics()
                    record_provider_failure(
                        fallback_prov,
                        fb_reply,
                        latency_sec=fb_elapsed_s,
                    )
                    logging.warning(f"Fallback provider '{fallback_prov}' also failed.")
            except AgentCommandCancelled:
                clear_turn_metrics()
                raise
            except Exception as fb_exc:
                fb_elapsed_s = max(0.0, time.monotonic() - fb_t0)
                clear_turn_metrics()
                if cancel_event and cancel_event.is_set():
                    raise AgentCommandCancelled("Prompt execution was cancelled by user")
                record_provider_failure(
                    fallback_prov,
                    str(fb_exc),
                    latency_sec=fb_elapsed_s,
                )
                logging.warning(
                    f"Fallback provider '{fallback_prov}' exception: {fb_exc}"
                )
                attempted_providers.add(fallback_prov)

    if cancel_event and cancel_event.is_set():
        raise AgentCommandCancelled("Prompt execution was cancelled by user")

    # If all failovers fail or none available, return the primary error message
    return primary_error_msg, primary_resolved_cid or conversation_id



# --- Endpoints ---

@app.get("/api/files")
async def get_files(request: Request, workspace: Optional[str] = None):
    verify_authorization(request)
    files = []
    workspace_path = APP_DIR
    if workspace:
        try:
            workspace_path = resolve_project_directory(clean_project_name(workspace))
        except Exception:
            workspace_path = APP_DIR
    if os.path.exists(workspace_path):
        for root, dirs, filenames in os.walk(workspace_path):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in IGNORED_SYSTEM_DIRS]
            for f in filenames:
                if f.startswith('.') or f in IGNORED_SYSTEM_DIRS:
                    continue
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, workspace_path)
                try:
                    size_bytes = os.path.getsize(full_path)
                    size_label = f"{size_bytes} B"
                    if size_bytes > 1024 * 1024:
                        size_label = f"{size_bytes / (1024*1024):.1f} MB"
                    elif size_bytes > 1024:
                        size_label = f"{size_bytes / 1024:.1f} KB"
                except:
                    size_label = "0 B"
                ext = os.path.splitext(f)[1]
                files.append({
                    "name": rel_path,
                    "type": ext.upper()[1:] if ext else "FILE",
                    "size": size_label
                })
    return JSONResponse(content={"files": files})

@app.get("/api/projects")
async def get_projects(request: Request):
    verify_authorization(request)
    projects = get_desktop_projects()
    return JSONResponse(content={
        "projects": projects,
        "custom_projects": _load_custom_projects(),
        "projects_roots": list(PROJECTS_ROOTS),
        # Retained for older web clients that show a single diagnostic path.
        "workspace_dir": PROJECTS_ROOTS[0] if PROJECTS_ROOTS else None,
        "app_dir": APP_DIR,
    })


@app.post("/api/projects", status_code=201)
async def create_project(request: Request, project_request: CreateProjectRequest):
    verify_authorization(request)
    try:
        project, project_path = create_project_directory(project_request.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        logging.error("Failed to create project: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Could not create the project in the configured project root",
        ) from exc

    return JSONResponse(
        status_code=201,
        content={
            "status": "success",
            "project": project,
            "project_path": project_path,
            "projects": get_desktop_projects(),
            "custom_projects": _load_custom_projects(),
        },
    )


@app.post("/api/projects/add-folder", status_code=201)
async def add_project_folder(request: Request, folder_request: AddProjectFolderRequest):
    verify_authorization(request)
    try:
        project, project_path = add_custom_project_folder(
            folder_request.path, folder_request.name
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        logging.error("Failed to add project folder: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Could not save the selected folder",
        ) from exc

    return JSONResponse(
        status_code=201,
        content={
            "status": "success",
            "project": project,
            "project_path": project_path,
            "projects": get_desktop_projects(),
            "custom_projects": _load_custom_projects(),
        },
    )


@app.delete("/api/projects/custom/{project_name}")
async def remove_project_folder(request: Request, project_name: str):
    verify_authorization(request)
    removed = remove_custom_project_folder(project_name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Custom folder {project_name!r} not found")
    return JSONResponse(
        content={
            "status": "success",
            "projects": get_desktop_projects(),
            "custom_projects": _load_custom_projects(),
        }
    )


@app.post("/api/projects/browse")
async def browse_project_folder(request: Request):
    verify_authorization(request)
    initial_dir = PROJECTS_ROOTS[0] if PROJECTS_ROOTS else None
    try:
        selected_path = await asyncio.to_thread(_open_native_folder_dialog, initial_dir)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail="Folder picker timed out") from exc
    except Exception as exc:
        logging.error("Failed to open folder picker: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Could not open the folder picker on this host. Please type or paste the folder path manually.",
        ) from exc

    if not selected_path:
        return JSONResponse(content={"status": "cancelled", "path": None})
    return JSONResponse(content={"status": "selected", "path": selected_path})


def _resolve_mapped_conversation_id(cid: str) -> str:
    if not cid:
        return cid
    with convo_id_mapping_lock:
        direct = convo_id_mapping.get(cid)
        if direct:
            return direct
        suffix = f":{cid}"
        for key, mapped in convo_id_mapping.items():
            if isinstance(key, str) and key.endswith(suffix) and mapped:
                return mapped
    return cid


def _get_active_task_conversations() -> List[dict]:
    now_ts = datetime.datetime.now().timestamp()
    active_convos: List[dict] = []
    seen_cids: set[str] = set()
    with chat_tasks_lock:
        for task in chat_tasks.values():
            if task.get("status") not in ("running", "queued"):
                continue
            cid = (task.get("resolved_conversation_id") or task.get("conversation_id") or "").strip()
            if not cid or cid in seen_cids:
                continue
            seen_cids.add(cid)
            raw_msg = (task.get("message") or "").strip()
            clean_title = re.sub(r"!\[.*?\]\(.*?\)", "", raw_msg).strip() or "Running task..."
            if len(clean_title) > 40:
                clean_title = clean_title[:40] + "..."
            active_convos.append({
                "id": cid,
                "title": clean_title,
                "project": clean_project_name(task.get("workspace") or "agy"),
                "provider": task.get("provider") or "agy",
                "model": task.get("model"),
                "timestamp": task.get("created_at") or now_ts,
                "time": "active",
                "active": True,
            })
    active_convos.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
    return active_convos


def _strip_conversation_messages(conversations: List[dict]) -> List[dict]:
    return [
        {k: v for k, v in convo.items() if k != "messages"}
        for convo in conversations
    ]


def _collect_conversations_summary(project: Optional[str] = None) -> List[dict]:
    canonical_convos = get_canonical_conversations()
    real_convos = get_real_conversations()
    for convo in real_convos:
        convo.setdefault("provider", "agy")
    codex_convos = get_codex_conversations()
    claude_convos = get_claude_conversations()
    kimi_convos = get_kimi_conversations()
    grok_convos = get_grok_conversations()
    muse_convos = get_muse_conversations()
    deepseek_convos = get_deepseek_conversations()
    zai_convos = get_zai_conversations()
    active_convos = _get_active_task_conversations()
    merged = merge_conversation_sources(
        canonical_convos,
        real_convos,
        codex_convos,
        claude_convos,
        kimi_convos,
        grok_convos,
        muse_convos,
        deepseek_convos,
        zai_convos,
        active_convos,
    )
    seen_ids = {c["id"] for c in merged}
    for c in SEED_CONVERSATIONS:
        if c["id"] not in seen_ids:
            merged.append({**c, "provider": "agy"})

    if project:
        merged = [c for c in merged if c["project"] == project]

    stripped = _strip_conversation_messages(merged)
    stripped.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
    return stripped


@app.get("/api/conversations")
async def get_conversations(request: Request, project: Optional[str] = None):
    verify_authorization(request)
    merged = await asyncio.to_thread(_collect_conversations_summary, project)
    return JSONResponse(content={"conversations": merged})


@app.get("/api/chat-history")
async def get_chat_history(request: Request):
    verify_authorization(request)
    merged = await asyncio.to_thread(_collect_conversations_summary, None)
    return JSONResponse(content={"conversations": merged})


def _load_conversation_details_sync(cid: str, token: Optional[str]) -> dict:
    lookup_cid = cid
    if lookup_cid not in in_memory_chats and not get_canonical_conversation(lookup_cid):
        mapped_cid = _resolve_mapped_conversation_id(lookup_cid)
        if mapped_cid and mapped_cid != lookup_cid:
            lookup_cid = mapped_cid

    messages = []
    project = None
    provider = "agy"
    model = None
    effort = None
    speed = None
    thinking = None
    canonical_record = get_canonical_conversation(lookup_cid)
    codex_record = get_codex_conversation(lookup_cid)
    claude_record = get_claude_conversation(lookup_cid)
    kimi_record = get_kimi_conversation(lookup_cid)
    grok_record = get_grok_conversation(lookup_cid)
    muse_record = get_muse_conversation(lookup_cid)
    deepseek_record = get_deepseek_conversation(lookup_cid)
    zai_record = get_zai_conversation(lookup_cid)

    # First check memory cache
    if lookup_cid in in_memory_chats:
        messages = in_memory_chats[lookup_cid]
        if canonical_record:
            project = canonical_record.get("project")
            provider = canonical_record.get("provider", "agy")
            model = canonical_record.get("model")
            effort = canonical_record.get("effort")
            speed = canonical_record.get("speed")
            thinking = canonical_record.get("thinking")
        elif codex_record:
            project = codex_record.get("project")
            provider = "codex"
            model = codex_record.get("model")
            effort = codex_record.get("effort")
            speed = codex_record.get("speed")
        elif claude_record:
            project = claude_record.get("project")
            provider = "claude"
            model = claude_record.get("model")
            effort = claude_record.get("effort")
            thinking = claude_record.get("thinking", True)
        elif kimi_record:
            project = kimi_record.get("project")
            provider = "kimi"
            model = kimi_record.get("model")
            thinking = True
        elif grok_record:
            project = grok_record.get("project")
            provider = "xai"
            model = grok_record.get("model")
            effort = grok_record.get("effort")
        elif muse_record:
            project = muse_record.get("project")
            provider = "muse"
            model = muse_record.get("model")
            effort = muse_record.get("effort")
        elif deepseek_record:
            project = deepseek_record.get("project")
            provider = "deepseek"
            model = deepseek_record.get("model")
        elif zai_record:
            project = zai_record.get("project")
            provider = "zai"
            model = zai_record.get("model")
            thinking = True
    elif canonical_record:
        messages = canonical_record.get("messages", [])
        project = canonical_record.get("project")
        provider = canonical_record.get("provider", "agy")
        model = canonical_record.get("model")
        effort = canonical_record.get("effort")
        speed = canonical_record.get("speed")
        thinking = canonical_record.get("thinking")
        in_memory_chats[lookup_cid] = messages
    elif codex_record:
        messages = codex_record.get("messages", [])
        project = codex_record.get("project")
        provider = "codex"
        model = codex_record.get("model")
        effort = codex_record.get("effort")
        speed = codex_record.get("speed")
        in_memory_chats[lookup_cid] = messages
    elif claude_record:
        messages = claude_record.get("messages", [])
        project = claude_record.get("project")
        provider = "claude"
        model = claude_record.get("model")
        effort = claude_record.get("effort")
        thinking = claude_record.get("thinking", True)
        in_memory_chats[lookup_cid] = messages
    elif kimi_record:
        messages = kimi_record.get("messages", [])
        project = kimi_record.get("project")
        provider = "kimi"
        model = kimi_record.get("model")
        thinking = True
        in_memory_chats[lookup_cid] = messages
    elif grok_record:
        messages = grok_record.get("messages", [])
        project = grok_record.get("project")
        provider = "xai"
        model = grok_record.get("model")
        effort = grok_record.get("effort")
        in_memory_chats[lookup_cid] = messages
    elif muse_record:
        messages = muse_record.get("messages", [])
        project = muse_record.get("project")
        provider = "muse"
        model = muse_record.get("model")
        effort = muse_record.get("effort")
        in_memory_chats[lookup_cid] = messages
    elif deepseek_record:
        messages = deepseek_record.get("messages", [])
        project = deepseek_record.get("project")
        provider = "deepseek"
        model = deepseek_record.get("model")
        in_memory_chats[lookup_cid] = messages
    elif zai_record:
        messages = zai_record.get("messages", [])
        project = zai_record.get("project")
        provider = "zai"
        model = zai_record.get("model")
        thinking = True
        in_memory_chats[lookup_cid] = messages
    else:
        # Check seed conversations
        for c in SEED_CONVERSATIONS:
            if c["id"] == lookup_cid:
                messages = c["messages"]
                project = c.get("project")
                break
        else:
            # Parse only the requested brain folder directly (O(1) instead of scanning all folders)
            real_convo = get_real_conversation_by_id(lookup_cid)
            if real_convo:
                in_memory_chats[lookup_cid] = real_convo["messages"]
                messages = real_convo["messages"]
                project = real_convo.get("project")
                model = real_convo.get("model")
                provider = real_convo.get("provider", "agy")
                effort = real_convo.get("effort")
                speed = real_convo.get("speed")
                thinking = real_convo.get("thinking")

    meta_all = _load_conversation_metadata()
    meta = meta_all.get(lookup_cid) or meta_all.get(cid) or {}
    if meta:
        if not model:
            model = meta.get("model")
        if not provider or provider == "agy":
            provider = meta.get("provider", provider)
        if not effort:
            effort = meta.get("effort")
        if not speed:
            speed = meta.get("speed")
        if thinking is None:
            thinking = meta.get("thinking")

    if not project:
        real_convo = get_real_conversation_by_id(lookup_cid)
        if real_convo and real_convo.get("project"):
            project = real_convo.get("project")
        else:
            project = get_conversation_project(lookup_cid)

    processed_messages = []
    for m in messages:
        # Normalize both file:// URIs and raw host filesystem paths when
        # replaying history. This keeps older AiPASS replies renderable after
        # a client reconnects or the conversation is reopened.
        content = rewrite_local_media_links(m["content"])
        msg_item: dict[str, Any] = {
            "role": m["role"],
            "content": content,
        }
        if m.get("role") == "assistant":
            norm_metrics = normalize_response_metrics(m.get("metrics"))
            if norm_metrics:
                msg_item["metrics"] = norm_metrics
        processed_messages.append(msg_item)

    # Add virtual messages for pending media that have been uploaded but not yet sent in a prompt
    actual_cid = _resolve_mapped_conversation_id(cid)
    pending_candidate_keys = []
    for cand in (actual_cid, lookup_cid, cid):
        if not cand:
            continue
        for key in (cand, sanitize_conversation_id(cand)):
            if key and key not in pending_candidate_keys:
                pending_candidate_keys.append(key)
    pending_list = []
    with pending_media_lock:
        for key in pending_candidate_keys:
            for item in pending_media.get(key, []):
                if item not in pending_list:
                    pending_list.append(item)
    for p in pending_list:
        token_part = f"token={token}&" if token else ""
        filename = urllib.parse.quote(os.path.basename(p), safe="")
        encoded_p = urllib.parse.quote(p, safe="")
        processed_messages.append({
            "role": "user",
            "content": f"![Attached Image](/api/media/{filename}?{token_part}path={encoded_p})"
        })

    # Include in-flight user message if this exact conversation is currently running/queued
    with chat_tasks_lock:
        matching_active = next(
            (
                t for t in chat_tasks.values()
                if t.get("status") in ("running", "queued")
                and (
                    t.get("conversation_id") in {cid, lookup_cid, actual_cid}
                    or t.get("resolved_conversation_id") in {cid, lookup_cid, actual_cid}
                )
            ),
            None,
        )
    if matching_active:
        if not project and matching_active.get("workspace"):
            project = clean_project_name(matching_active["workspace"])
        if not model and matching_active.get("model"):
            model = matching_active["model"]
        if (not provider or provider == "agy") and matching_active.get("provider"):
            provider = matching_active["provider"]
        inflight_raw = (matching_active.get("user_visible_message") or matching_active.get("message") or "").strip()
        inflight_text = (matching_active.get("message") or "").strip()
        if inflight_raw:
            inflight_content = rewrite_local_media_links(inflight_raw)
            check_needle = inflight_text or inflight_content
            already_present = any(
                m.get("role") == "user" and check_needle in (m.get("content") or "")
                for m in processed_messages[-2:]
            )
            if not already_present:
                processed_messages.append({"role": "user", "content": inflight_content})

    return {
        "messages": processed_messages,
        "project": project,
        "provider": provider,
        "model": model,
        "effort": effort,
        "speed": speed,
        "thinking": thinking,
    }


@app.get("/api/conversation/{cid}")
async def get_conversation_details(cid: str, request: Request):
    verify_authorization(request)
    auth_header = request.headers.get("Authorization")
    token = None
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ")[1]
    else:
        token = request.query_params.get("token")

    payload = await asyncio.to_thread(_load_conversation_details_sync, cid, token)
    return JSONResponse(content=payload)

def _is_question_card_reply(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped.startswith("{") or '"question"' not in stripped:
        return False
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return False
    return (
        isinstance(parsed, dict)
        and parsed.get("type") == "question"
        and isinstance(parsed.get("question"), str)
        and isinstance(parsed.get("options"), list)
    )


def build_chat_response(request: ChatRequest, progress_callback=None, cancel_event=None, task_id=None):
    metrics_token = current_turn_metrics_var.set(None)
    try:
        return _build_chat_response_inner(
            request,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            task_id=task_id,
        )
    finally:
        current_turn_metrics_var.reset(metrics_token)


def _build_chat_response_inner(request: ChatRequest, progress_callback=None, cancel_event=None, task_id=None):
    if cancel_event is None and task_id:
        cancel_event = chat_task_cancel_events.get(task_id)
    if cancel_event is None and current_task_id_var.get():
        cancel_event = chat_task_cancel_events.get(current_task_id_var.get())

    if cancel_event and cancel_event.is_set():
        raise AgentCommandCancelled("Prompt execution was cancelled by user")

    cwd_path = os.getcwd()
    message = request.message
    model_entry = resolve_chat_model(request)
    model = model_entry["id"]
    workspace = request.workspace
    target = request.target
    conversation_id = request.conversation_id
    provider = model_entry["provider"]
    capabilities = model_entry["capabilities"]
    effort = request.effort or "Medium"
    speed = request.speed or "Standard"
    if request.thinking is None:
        thinking = (provider != "local") and capabilities["thinking"]
    else:
        thinking = bool(request.thinking) and capabilities["thinking"]
    if capabilities["thinking_required"]:
        thinking = True
    if provider == "codex":
        if effort not in capabilities["effort"]:
            raise ValueError(
                f"Effort {effort} is not supported by model {model}"
            )
        if speed not in capabilities["speed"]:
            raise ValueError(
                f"Speed {speed} is not supported by model {model}"
            )
        effort, _ = normalize_codex_effort(effort, model)
        speed, _ = normalize_codex_speed(speed, model)
    elif provider == "claude":
        if capabilities["effort"]:
            if effort not in capabilities["effort"]:
                raise ValueError(
                    f"Effort {effort} is not supported by model {model}"
                )
            effort, _ = normalize_claude_effort(request.effort, model)
    elif provider == "xai" and capabilities["effort"]:
        if effort not in capabilities["effort"]:
            raise ValueError(
                f"Effort {effort} is not supported by model {model}"
            )
        effort, _ = normalize_grok_effort(effort, model)

    project_id = clean_project_name(workspace or "agy")
    try:
        cwd_path = resolve_project_directory(project_id)
    except Exception:
        pass
    if provider == "codex":
        actual_cid = convo_id_mapping.get(
            f"codex:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "claude":
        actual_cid = convo_id_mapping.get(
            f"claude:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "kimi":
        actual_cid = convo_id_mapping.get(
            f"kimi:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "xai":
        actual_cid = convo_id_mapping.get(
            f"xai:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "muse":
        actual_cid = convo_id_mapping.get(
            f"muse:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "deepseek":
        actual_cid = convo_id_mapping.get(
            f"deepseek:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "zai":
        actual_cid = convo_id_mapping.get(
            f"zai:{project_id}:{conversation_id}",
            conversation_id,
        )
    elif provider == "local":
        actual_cid = convo_id_mapping.get(
            f"local:{project_id}:{conversation_id}",
            conversation_id,
        )
    else:
        actual_cid = convo_id_mapping.get(
            f"{project_id}:{conversation_id}",
            convo_id_mapping.get(conversation_id, conversation_id),
        )
    
    # Prepend any pending media files to the message
    pending_keys = []
    for key in (
        actual_cid,
        sanitize_conversation_id(actual_cid) if actual_cid else "",
        conversation_id,
        sanitize_conversation_id(conversation_id) if conversation_id else "",
    ):
        if key and key not in pending_keys:
            pending_keys.append(key)
    attached_media = []
    with pending_media_lock:
        for key in pending_keys:
            attached_media.extend(pending_media.pop(key, []))
    
    # Check for video sources (either /watch command, attached video files, or direct video URL)
    msg_strip = message.strip()
    video_source_found = extract_video_target(msg_strip, attached_media)

    if msg_strip.startswith("/watch") and not video_source_found:
        # User typed /watch without a valid video URL or video attachment -> return friendly guidance immediately
        return WATCH_HELP_RESPONSE, actual_cid

    if video_source_found:
        if cancel_event and cancel_event.is_set():
            raise AgentCommandCancelled("Prompt execution was cancelled by user")
        try:
            if progress_callback:
                progress_callback("progress", "🎥 Processing video: extracting frames & transcript...")
            v_cache_dir = Path(cwd_path) / ".kookai_cache" / "video" / f"v_{uuid.uuid4().hex[:8]}"
            v_res = process_video_source(video_source_found, out_dir=v_cache_dir)
            # Remove original raw video files from attached_media since video_processor converted them into frames + transcript
            attached_media = [p for p in attached_media if not p.lower().endswith(('.mp4', '.mov', '.mkv', '.webm'))]
            if v_res.get("frame_paths"):
                attached_media.extend(v_res["frame_paths"])
            message += "\n\n" + v_res.get("prompt_summary", "")
        except Exception as v_err:
            logging.warning(f"Video processing failed for {video_source_found}: {v_err}")
            message += f"\n\n[Note: Video processing skipped or failed: {v_err}]"

    # Normalize and partition attached_media into image files vs other attached documents
    attached_media = [os.path.normpath(p) for p in attached_media if p]
    image_media = [
        p for p in attached_media
        if os.path.splitext(p)[1].lower() in ATTACHED_IMAGE_EXTENSIONS
    ]
    other_media = [
        p for p in attached_media
        if p not in image_media
        and not p.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))
    ]

    if image_media:
        # Cap image markdown snippets to max 5 to prevent UI/prompt length overflow
        capped_images = image_media[:5]
        media_md = "\n".join([f"![Attached Image]({_to_local_file_uri(p)})" for p in capped_images])
        user_visible_message = f"{media_md}\n\n{message}" if message else media_md
    else:
        capped_images = []
        user_visible_message = message

    # Never inject `![Attached Image](file:///...)` Markdown into the CLI prompt:
    # `agy --print` terminates with an error on `file://` image Markdown (including
    # when another provider fails over to `agy`). Instead, give every CLI explicit
    # normalized filesystem paths + tool-reading instructions while keeping
    # `user_visible_message` intact for UI bubbles and canonical history.
    non_frame_images = [
        p for p in capped_images
        if ".kookai_cache" not in p and "kookai-video-" not in p
    ]
    capped_other_media = other_media[:5]
    attachment_blocks: List[str] = []
    for p in non_frame_images:
        attachment_blocks.append(
            f"[Attached Image File: {p}]\n"
            "Please inspect/read this attached image file directly using your file-reading tool "
            "(e.g., read_file / Read / view_file) before answering."
        )
    for p in capped_other_media:
        attachment_blocks.append(
            f"[Attached Media File: {p}]\n"
            "Please inspect/read this attached file directly using your file-reading tool "
            "(e.g., read_file / Read / view_file) before answering."
        )

    if (image_media or capped_other_media) and not message.strip():
        base_cli_message = "Please inspect and analyze the attached file(s)."
    else:
        base_cli_message = message

    if attachment_blocks:
        message = f"{base_cli_message}\n\n" + "\n".join(attachment_blocks)
    else:
        message = base_cli_message

    if task_id:
        with chat_tasks_lock:
            task_entry = chat_tasks.get(task_id)
            if task_entry is not None:
                task_entry["user_visible_message"] = user_visible_message

    def execute_selected(prompt: str):
        if cancel_event and cancel_event.is_set():
            raise AgentCommandCancelled("Prompt execution was cancelled by user")
        attachment_paths = (image_media + other_media)[:10]
        cwd_path = resolve_workspace_dir_safely(workspace)
        
        # Inject workspace alignment preferences if present and not currently initiating a new grill prompt
        align_ctx = get_workspace_alignment_context(cwd_path)
        if align_ctx and not (prompt.startswith("[SYSTEM: INTERACTIVE GRILL") or prompt.startswith("[SYSTEM: GRILL")):
            prompt = prompt + align_ctx

        return run_selected_cli(
            prompt,
            model,
            conversation_id,
            target,
            workspace,
            provider,
            effort,
            speed,
            thinking,
            attachment_paths,
            progress_callback,
            cancel_event=cancel_event,
            task_id=task_id,
            profile_id=request.profile_id,
        )

    msg_lower = message.strip().lower()

    if msg_lower.startswith("/grill-me") or msg_lower.startswith("/grill-with-docs"):
        is_docs_mode = msg_lower.startswith("/grill-with-docs")
        # Initialize the 3-step grill interview state
        interview_states[actual_cid] = {
            "mode": "grill-with-docs" if is_docs_mode else "grill",
            "answers": []
        }
        
        mode_label = "GRILL-WITH-DOCS" if is_docs_mode else "GRILL-ME"
        docs_instruction = (
            " Ground your questions in project documentation (CONTEXT.md, docs/adr/, software specs, and alignment_preferences.json)."
            if is_docs_mode else ""
        )
        
        grill_init_prompt = (
            f"[SYSTEM: INTERACTIVE {mode_label} MODE INITIATED (QUESTION 1 OF 3)]\n"
            f"The user wants to align on design decisions and project requirements for this workspace using an interactive {mode_label.lower()} interview.{docs_instruction}\n"
            "Please analyze the workspace files and codebase context to identify 3 important open questions, design choices, configuration options, tech stack preferences, or architectural trade-offs that need user alignment.\n"
            "Generate Question 1 of 3 in the following JSON format so the UI can render an interactive question card.\n"
            "Output ONLY the JSON object, with no markdown code blocks or extra text outside the JSON.\n\n"
            "JSON Format:\n"
            "{\n"
            '  "type": "question",\n'
            '  "question": "The question text here?",\n'
            '  "options": [\n'
            '    "(Recommended) Choice A text",\n'
            '    "Choice B text"\n'
            "  ],\n"
            '  "allow_other": true\n'
            "}"
        )
        
        reply, resolved_cid = execute_selected(grill_init_prompt)
        
        # Clean JSON format by extracting JSON structure or stripping markdown formatting if present
        reply_clean = reply.strip()
        json_match = re.search(r'(\{[\s\S]*?"type"\s*:\s*"question"[\s\S]*?\})', reply_clean)
        if json_match:
            reply_clean = json_match.group(1).strip()
        else:
            if reply_clean.startswith("```json"):
                reply_clean = reply_clean[7:]
            elif reply_clean.startswith("```"):
                reply_clean = reply_clean[3:]
            if reply_clean.endswith("```"):
                reply_clean = reply_clean[:-3]
            reply_clean = reply_clean.strip()
        
        is_valid_q = False
        try:
            parsed = json.loads(reply_clean)
            if isinstance(parsed, dict) and parsed.get("type") == "question" and "question" in parsed and "options" in parsed:
                reply = json.dumps(parsed)
                is_valid_q = True
        except Exception:
            pass
            
        if not is_valid_q:
            # Fallback to default interview question 1
            reply = json.dumps(DEFAULT_INTERVIEW_QUESTIONS[0])

    elif actual_cid in interview_states:
        state = interview_states[actual_cid]
        user_response = message.strip()
        is_docs_mode = state.get("mode") == "grill-with-docs"
        
        state.setdefault("answers", []).append({
            "step": len(state.get("answers", [])) + 1,
            "answer": user_response
        })
        
        answers_collected = state.get("answers", [])
        num_answers = len(answers_collected)
        
        history_lines = [f"Question {ans['step']}: User answered '{ans['answer']}'" for ans in answers_collected]
        history_summary = "\n".join(history_lines)
        
        if num_answers < 3:
            next_q_num = num_answers + 1
            mode_label = "GRILL-WITH-DOCS" if is_docs_mode else "GRILL-ME"
            grill_continue_prompt = (
                f"[SYSTEM: {mode_label} INTERVIEW - QUESTION {next_q_num} OF 3]\n"
                f"The user selected/responded to Question {num_answers}: \"{user_response}\"\n\n"
                f"Previous responses collected in this session:\n{history_summary}\n\n"
                f"Please analyze the workspace context and previous answers, then output Question {next_q_num} of 3 in the exact JSON format below.\n"
                "Output ONLY the JSON object, with no markdown code blocks or extra text outside the JSON:\n"
                "{\n"
                '  "type": "question",\n'
                '  "question": "The question text here?",\n'
                '  "options": [\n'
                '    "(Recommended) Choice A text",\n'
                '    "Choice B text"\n'
                "  ],\n"
                '  "allow_other": true\n'
                "}"
            )
            
            reply, resolved_cid = execute_selected(grill_continue_prompt)
            
            reply_clean = reply.strip()
            json_match = re.search(r'(\{[\s\S]*?"type"\s*:\s*"question"[\s\S]*?\})', reply_clean)
            if json_match:
                reply_clean = json_match.group(1).strip()
            else:
                if reply_clean.startswith("```json"):
                    reply_clean = reply_clean[7:]
                elif reply_clean.startswith("```"):
                    reply_clean = reply_clean[3:]
                if reply_clean.endswith("```"):
                    reply_clean = reply_clean[:-3]
                reply_clean = reply_clean.strip()
            
            is_valid_q = False
            try:
                parsed = json.loads(reply_clean)
                if isinstance(parsed, dict) and parsed.get("type") == "question" and "question" in parsed and "options" in parsed:
                    reply = json.dumps(parsed)
                    is_valid_q = True
            except Exception:
                pass
                
            if not is_valid_q:
                # Fallback to default interview question for this step
                fallback_idx = min(next_q_num - 1, len(DEFAULT_INTERVIEW_QUESTIONS) - 1)
                reply = json.dumps(DEFAULT_INTERVIEW_QUESTIONS[fallback_idx])
        else:
            # 3 questions answered! Conclude interview & trigger implementation
            del interview_states[actual_cid]
            mode_label = "GRILL-WITH-DOCS" if is_docs_mode else "GRILL-ME"
            docs_reqs = (
                "\n4. Update CONTEXT.md with any new domain terminology, architecture choices, or state rules.\n"
                "5. Create a new Architecture Decision Record (ADR) file under docs/adr/NNNN-<title>.md documenting context, decision, and consequences."
                if is_docs_mode else ""
            )
            
            grill_finish_prompt = (
                f"[SYSTEM: {mode_label} INTERVIEW COMPLETED - IMPLEMENTATION & FINAL SUMMARY]\n"
                f"The user has completed all 3 questions in the interactive {mode_label.lower()} alignment interview.\n\n"
                f"User Selected Answers:\n{history_summary}\n\n"
                "You MUST do the following:\n"
                "1. Briefly summarize the 3 design/requirement decisions made by the user.\n"
                "2. Proceed IMMEDIATELY to implement all 3 chosen preferences into the workspace codebase. Modify or create all necessary project files, code components, or configuration files to reflect the user's selected choices.\n"
                f"3. Provide a concise summary of the implementation actions and code changes executed.{docs_reqs}"
            )
            
            reply, resolved_cid = execute_selected(grill_finish_prompt)
            
            cwd_path = resolve_workspace_dir_safely(workspace)
            project_id = os.path.basename(cwd_path)
            pref_file = os.path.join(cwd_path, "alignment_preferences.json")
            pref_md_file = os.path.join(cwd_path, "alignment_preferences.md")
            agents_file = os.path.join(cwd_path, ".agents", "AGENTS.md")
            
            pref_data = {
                "project": project_id,
                "timestamp": datetime.datetime.now().isoformat(),
                "summary": reply,
                "answers": answers_collected
            }
            
            try:
                os.makedirs(cwd_path, exist_ok=True)
                with open(pref_file, "w", encoding="utf-8") as f:
                    json.dump(pref_data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                logging.error(f"Failed to save final alignment JSON: {e}")
                
            try:
                with open(pref_md_file, "w", encoding="utf-8") as f:
                    f.write(f"# Design Alignment Summary\n\nDate: {datetime.datetime.now().isoformat()}\n\n{reply}")
                
                os.makedirs(os.path.dirname(agents_file), exist_ok=True)
                file_existed = os.path.exists(agents_file)
                with open(agents_file, "a", encoding="utf-8") as f:
                    if not file_existed:
                        f.write("# Workspace Rules & Customizations\n\n")
                    f.write(f"\n## Design Alignment & Workspace Preferences ({datetime.date.today().isoformat()})\n\n{reply}\n")
            except Exception as e:
                logging.error(f"Failed to save markdown alignment log: {e}")
    elif msg_lower.startswith("/fable5") or msg_lower.startswith("/fable-5"):
        prefix_len = 8 if msg_lower.startswith("/fable-5") else 7
        fable_text = message[prefix_len:].strip()
        if not fable_text:
            reply = (
                "🛡️ **Fable-5 Framework & Operational Specification**\n\n"
                "Please specify a task or objective after `/fable5`.\n\n"
                "**Example:**\n"
                "`/fable5 fix authentication token race condition in session manager`\n\n"
                "**Core Capabilities:**\n"
                "1. **Complex Debugging**: สืบหา Root Cause โดยสร้าง One-Command Reproduce (OCR) ก่อนแตะโค้ด\n"
                "2. **System Architecture & Design**: แยก Component ตาม Verification Boundaries และทำ Spike Load-Bearing Unknowns\n"
                "3. **Precision Refactoring**: ป้องกันผลกระทบวงกว้างด้วยระบบ Sibling Sweep\n"
                "4. **Deep Research**: ใช้หลักการ Refutation Check แยกแยะข้อเท็จจริงออกจากความเห็น\n"
                "5. **Multi-Agent Orchestration**: รับบทบาท Lead Architect (Sol) คุมทีม Worker (Terra, Luna, Codex)\n\n"
                "**The 8-Step Loop:**\n"
                "`Read Fully First` ➔ `4-Box Framing` ➔ `Unknown First` ➔ `Fan-Out / Serial` ➔ `Reality Check` ➔ `Self-Refutation` ➔ `Plan-Change Test` ➔ `Anti-Stall Guard`"
            )
            resolved_cid = conversation_id
        else:
            wrapped_message = (
                "[SYSTEM: FABLE-5 8-STEP FRAMEWORK ACTIVATED]\n"
                "You are operating strictly under the Fable-5 High-Reliability Engineering Framework.\n"
                "Core Creed: 'ย่องานตามขอบเขตที่ตรวจสอบได้, พิสูจน์กับโลกความจริง (ไม่ใช่เชื่อความคิดตัวเอง), และเลือกก้าวถัดไปด้วยสิ่งที่จะเปลี่ยนแผนงาน'\n\n"
                "MANDATORY INVARIANTS & INSTRUCTIONS:\n"
                "1. Always output the 4-Box Framing upfront:\n"
                "   ### 🎯 Fable-5 Framing (4-Box)\n"
                "   - Goal: [single measurable sentence]\n"
                "   - Context: [environment & constraints]\n"
                "   - Scope: [IN: what will be touched] | [OUT: what will not be touched]\n"
                "   - Done Check: [empirical verification / command]\n"
                "2. Read Fully First: Inspect real code and configuration files before making assumptions.\n"
                "3. Unknown First: Attack highest-risk or load-bearing unknowns first.\n"
                "4. One-Command Reproduce (OCR): For bug fixes, establish a single reproduction command before editing code.\n"
                "5. Sibling Sweep: For refactoring, audit all callers and dependencies.\n"
                "6. Reality Check (No Diff-Belief): Verify only via real terminal execution, never assume correctness from diffs alone.\n"
                "7. Self-Refutation: Ask 'What could prove this wrong?' and verify edge cases.\n"
                "8. Anti-Stall Guard: Never end with empty commentary; execute the required tools immediately.\n\n"
                f"User Task:\n{fable_text}"
            )
            reply, resolved_cid = execute_selected(wrapped_message)
    elif msg_lower.startswith("/impeccable"):
        impeccable_text = message[11:].strip()
        if not impeccable_text:
            reply = (
                "🎨 **Impeccable Design Specialist & Frontend Craft**\n\n"
                "Please specify a UI task or subcommand after `/impeccable`.\n\n"
                "**Common Commands:**\n"
                "- `/impeccable audit [target]`: Technical quality checks (a11y, responsive, contrast, perf)\n"
                "- `/impeccable polish [target]`: Final craft pass, micro-spacing, typography & layout hierarchy\n"
                "- `/impeccable critique [target]`: UX design review with heuristic scoring\n"
                "- `/impeccable bolder [target]`: Amplify timid or bland designs with distinct personality\n"
                "- `/impeccable quieter [target]`: Tone down aggressive or overstimulating designs\n"
                "- `/impeccable harden [target]`: Edge cases, empty states, error states, and i18n resilience\n"
                "- `/impeccable animate [target]`: Purposeful animations, transitions, and micro-interactions\n"
                "- `/impeccable shape [feature]`: Plan UX/UI architecture before writing frontend code\n\n"
                "**Examples:**\n"
                "`/impeccable polish ChatScreen input bar and send button`\n"
                "`/impeccable audit mobile UI for accessibility and touch targets`"
            )
            resolved_cid = conversation_id
        else:
            wrapped_message = (
                "[SYSTEM: IMPECCABLE DESIGN SPECIALIST ACTIVATED]\n"
                "You are operating as an award-winning design director with impeccable craft and frontend expertise.\n"
                "Ground design decisions in the workspace's PRODUCT.md and DESIGN.md guidelines.\n\n"
                "CORE PRINCIPLES & OPERATIONAL INVARIANTS:\n"
                "1. Exceptional Craft: Production-grade code, sharp visual hierarchy, zero AI slop, no gimmicky glows, no unreadable micro-text.\n"
                "2. State Over Decoration: Every chip, badge, or animation must communicate real state.\n"
                "3. Bounded Verification: Inspect desktop/mobile viewports together, fix defects in a single focused batch.\n"
                "4. Refinement vs Redesign: Refinement preserves existing identity and copy; redesign replaces with intentional new concepts.\n\n"
                f"Design Task:\n{impeccable_text}"
            )
            reply, resolved_cid = execute_selected(wrapped_message)
    elif msg_lower.startswith("/goal"):
        goal_text = message[5:].strip()
        if not goal_text:
            reply = (
                "🎯 **Goal Mode**: Please specify a goal after the command.\n\n"
                "Example:\n"
                "`/goal build a login page with validation`"
            )
            resolved_cid = conversation_id
        else:
            wrapped_message = (
                "[SYSTEM: GOAL MODE INITIATED]\n"
                "The user has requested you to run in extra-thorough, goal-oriented mode to achieve the following objective. "
                "Do not stop until the objective is fully completed, verified, and all tests pass.\n\n"
                f"Objective:\n{goal_text}"
            )
            reply, resolved_cid = execute_selected(wrapped_message)
    elif msg_lower.startswith("/learn"):
        rule_text = message[6:].strip()
        if not rule_text:
            reply = (
                "💡 **Learn Mode**: Please specify a rule or instruction you want me to remember.\n\n"
                "Example:\n"
                "`/learn always use double quotes for React components`"
            )
            resolved_cid = conversation_id
        else:
            project_id = clean_project_name(workspace or "agy")
            cwd_path = resolve_project_directory(project_id)
            if provider in {"codex", "kimi", "xai"}:
                agents_file = os.path.join(cwd_path, "AGENTS.md")
            elif provider == "claude":
                agents_file = os.path.join(cwd_path, "CLAUDE.md")
            else:
                agents_file = os.path.join(cwd_path, ".agents", "AGENTS.md")
            agents_dir = os.path.dirname(agents_file)
            
            try:
                os.makedirs(agents_dir, exist_ok=True)
                file_existed = os.path.exists(agents_file)
                with open(agents_file, "a", encoding="utf-8") as f:
                    if not file_existed:
                        f.write("# Workspace Rules & Customizations\n\n")
                    f.write(f"- {rule_text}\n")
                
                reply = (
                    "💾 **Rule Learned & Persisted!**\n\n"
                    f"I have added the following rule to your workspace rules file:\n"
                    f"📁 `{agents_file}`\n\n"
                    f"**Learned Rule**:\n"
                    f"> {rule_text}\n\n"
                    "All future KookAI agent interactions in this workspace will now respect this rule."
                )
            except Exception as e:
                reply = f"❌ **Error saving rule**: {str(e)}"
            resolved_cid = conversation_id
    elif msg_lower.startswith("/browser") and not message[8:].strip():
        reply = (
            "🌐 **Browser Mode**: Please specify a web task or URL after the command.\n\n"
            "Example:\n"
            "`/browser search npm package info for lodash`"
        )
        resolved_cid = conversation_id
    elif msg_lower.startswith("/help"):
        reply = (
            "💡 **Available Commands & Help Guide**\n\n"
            "- `/fable5 <task>`: Run task under Fable-5 high-reliability 8-step framework.\n"
            "- `/impeccable <task>`: Craft out-of-distribution UI design, audit, polish, or critique.\n"
            "- `/goal <task>`: Start an extra-thorough, goal-oriented workflow on the workspace.\n"
            "- `/browser <task>`: Command browser subagent for web tasks.\n"
            "- `/grill-me`: Start an interactive design/requirement alignment session and save preferences.\n"
            "- `/grill-with-docs`: Start an interactive documentation-driven architecture alignment session (updates CONTEXT.md & generates ADRs).\n"
            "- `/learn <instruction>`: Instruct me to remember a specific rule or config for this workspace.\n"
            "- `@<filename>`: Reference file context in your message.\n\n"
            "Using model: **" + model + "** on target **" + target + "** inside workspace **" + workspace + "**."
        )
        resolved_cid = conversation_id
    else:
        reply, resolved_cid = execute_selected(message)

    if resolved_cid != actual_cid:
        with interview_states_lock:
            if actual_cid in interview_states:
                interview_states[resolved_cid] = interview_states.pop(actual_cid)
        with in_memory_chats_lock:
            if actual_cid in in_memory_chats:
                existing_chats = in_memory_chats.pop(actual_cid)
                if resolved_cid not in in_memory_chats:
                    in_memory_chats[resolved_cid] = existing_chats
                else:
                    in_memory_chats[resolved_cid] = existing_chats + in_memory_chats[resolved_cid]

    turn_metrics = (
        None
        if (is_execution_failure(reply) or _is_question_card_reply(reply))
        else get_recorded_turn_metrics()
    )

    with in_memory_chats_lock:
        if resolved_cid not in in_memory_chats:
            in_memory_chats[resolved_cid] = []
        in_memory_chats[resolved_cid].append({"role": "user", "content": user_visible_message})
        in_memory_chats[resolved_cid].append(
            _build_persisted_message_entry("assistant", reply, turn_metrics)
        )
        chat_snapshot = list(in_memory_chats[resolved_cid])

    persist_conversation_metadata(
        resolved_cid,
        project_id,
        model,
        provider,
        effort if provider in {"codex", "claude", "xai", "muse"} and capabilities["effort"] else None,
        speed if provider == "codex" else None,
        thinking if provider in {"claude", "kimi", "xai", "muse", "zai", "local"} else None,
    )

    # agy's native transcript is not guaranteed to be written by every CLI
    # version. Keep the UI's complete transcript in KookAI's canonical store so
    # the latest conversation survives both app and server restarts.
    if provider in {"agy", "local"}:
        persist_canonical_conversation(
            resolved_cid,
            project_id,
            model,
            provider,
            chat_snapshot,
        )

    if provider == "codex":
        persist_codex_exchange(
            resolved_cid,
            project_id,
            model,
            effort,
            speed,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )
    elif provider == "claude":
        persist_claude_exchange(
            resolved_cid,
            project_id,
            model,
            effort,
            thinking,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )
    elif provider == "kimi":
        persist_kimi_exchange(
            resolved_cid,
            project_id,
            model,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )
    elif provider == "xai":
        persist_grok_exchange(
            resolved_cid,
            project_id,
            model,
            effort if capabilities["effort"] else None,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )
    elif provider == "muse":
        persist_muse_exchange(
            resolved_cid,
            project_id,
            model,
            effort if capabilities["effort"] else None,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )
    elif provider == "deepseek":
        persist_deepseek_exchange(
            resolved_cid,
            project_id,
            model,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )
    elif provider == "zai":
        persist_zai_exchange(
            resolved_cid,
            project_id,
            model,
            user_visible_message,
            reply,
            metrics=turn_metrics,
        )

    processed_reply = rewrite_local_media_links(reply)
    return {
        "status": "success",
        "reply": processed_reply,
        "conversation_id": resolved_cid,
        "provider": provider,
        "model": model,
        "effort": effort if provider in {"codex", "claude", "xai", "muse"} and capabilities["effort"] else None,
        "speed": speed if provider == "codex" else None,
        "thinking": thinking if provider in {"claude", "kimi", "xai", "muse", "local"} else None,
        "metrics": turn_metrics,
    }


def append_chat_task_event(task_id: str, event_type: str, message: str):
    clean = (message or "").strip()
    if not clean:
        return
    if len(clean) > 500:
        clean = clean[:497] + "..."

    with chat_tasks_lock:
        task = chat_tasks.get(task_id)
        if not task:
            return
        events = task.get("events")
        if events is None:
            events = task["events"] = []
        if events and events[-1]["type"] == event_type and events[-1]["message"] == clean:
            return
        seq = task.get("next_seq", len(events))
        task["next_seq"] = seq + 1
        events.append({
            "seq": seq,
            "type": event_type,
            "message": clean,
            "timestamp": datetime.datetime.now().timestamp()
        })
        if len(events) > 200:
            del events[:-200]


def finish_chat_task(task_id: str, status: str, result: dict):
    with chat_tasks_lock:
        task = chat_tasks.get(task_id)
        if not task:
            return
        if task.get("status") == "cancelled" and status != "cancelled":
            return
        task["status"] = status
        task["result"] = result
        task["completed_at"] = datetime.datetime.now().timestamp()


def _build_session_lock_key(workspace: Optional[str], conversation_id: Optional[str]) -> str:
    cid = (conversation_id or "").strip()
    if not cid:
        return ""
    project_id = clean_project_name(workspace or "agy")
    with convo_id_mapping_lock:
        resolved = convo_id_mapping.get(f"{project_id}:{cid}") or convo_id_mapping.get(cid) or cid
    return f"{project_id}:{resolved}"


def cancel_chat_task(task_id: str) -> dict:
    session_key = ""
    with chat_tasks_lock:
        task = chat_tasks.get(task_id)
        if not task:
            return {"success": False, "error": "not_found", "detail": "Task not found"}

        status = task.get("status")
        if status in ("success", "error", "cancelled"):
            return {
                "success": True,
                "status": status,
                "task_id": task_id,
                "message": f"Task already finished with status '{status}'"
            }

        session_key = task.get("session_key", "")
        task["status"] = "cancelled"
        task["completed_at"] = datetime.datetime.now().timestamp()
        if not task.get("result"):
            task["result"] = {
                "status": "cancelled",
                "reply": "⏹️ **Prompt cancelled by user**",
                "conversation_id": task.get("conversation_id")
            }

    if session_key:
        release_session_lock(session_key, task_id=task_id)
    release_session_lock_by_task(task_id)

    # Signal cancellation event
    cancel_event = chat_task_cancel_events.get(task_id)
    if cancel_event:
        cancel_event.set()

    # Terminate active process if running
    with chat_task_active_procs_lock:
        proc_tuple = chat_task_active_procs.get(task_id)
        if proc_tuple:
            proc, pgid = proc_tuple
            try:
                kill_process_tree(proc, pgid)
            except Exception as e:
                logging.warning(f"Error terminating process for task {task_id}: {e}")

    # Record cancellation event
    append_chat_task_event(task_id, "info", "⏹️ Prompt execution cancelled by user.")

    # Clear DB locks if conversation was active
    convo_id = task.get("conversation_id")
    if convo_id:
        try:
            kill_processes_locking_db(convo_id)
        except Exception:
            pass

    return {
        "success": True,
        "status": "cancelled",
        "task_id": task_id
    }


def _acquire_worker_slot_with_cancel(task_id: str, cancel_event: threading.Event) -> bool:
    """Acquire a bounded worker slot without blocking cancellation or starving other projects."""
    if chat_task_semaphore.acquire(blocking=False):
        return True

    with chat_tasks_lock:
        task = chat_tasks.get(task_id)
        if task and task.get("status") == "running":
            task["status"] = "queued"
    append_chat_task_event(
        task_id,
        "progress",
        "⏳ Queued — waiting for an available parallel worker slot...",
    )

    while not cancel_event.is_set():
        if chat_task_semaphore.acquire(timeout=0.15):
            if cancel_event.is_set():
                chat_task_semaphore.release()
                return False
            with chat_tasks_lock:
                task = chat_tasks.get(task_id)
                if task and task.get("status") == "queued":
                    task["status"] = "running"
            return True
    return False


def run_chat_task(task_id: str, request_data: dict):
    token = current_task_id_var.set(task_id)
    cancel_event = chat_task_cancel_events.get(task_id)
    if cancel_event is None:
        cancel_event = threading.Event()
        chat_task_cancel_events[task_id] = cancel_event
    slot_acquired = False
    try:
        if cancel_event.is_set():
            finish_chat_task(task_id, "cancelled", {
                "status": "cancelled",
                "reply": "⏹️ **Prompt cancelled by user**",
                "conversation_id": request_data.get("conversation_id")
            })
            return

        slot_acquired = _acquire_worker_slot_with_cancel(task_id, cancel_event)
        if not slot_acquired or cancel_event.is_set():
            finish_chat_task(task_id, "cancelled", {
                "status": "cancelled",
                "reply": "⏹️ **Prompt cancelled by user**",
                "conversation_id": request_data.get("conversation_id")
            })
            return

        chat_request = ChatRequest(**request_data)
        append_chat_task_event(task_id, "progress", "Thinking...")
        result = build_chat_response(
            chat_request,
            progress_callback=lambda event_type, message: append_chat_task_event(task_id, event_type, message),
            cancel_event=cancel_event,
            task_id=task_id,
        )
        if isinstance(result, dict) and result.get("conversation_id"):
            with chat_tasks_lock:
                task_rec = chat_tasks.get(task_id)
                if task_rec and result["conversation_id"] != task_rec.get("conversation_id"):
                    task_rec["resolved_conversation_id"] = result["conversation_id"]
        finish_chat_task(task_id, "success", result)
    except AgentCommandCancelled as e:
        logging.info(f"Chat task {task_id} was cancelled: {e}")
        append_chat_task_event(task_id, "info", "⏹️ Prompt cancelled.")
        convo_id = request_data.get("conversation_id")
        user_msg = request_data.get("message", "")
        if convo_id:
            with convo_id_mapping_lock:
                actual_cid = convo_id_mapping.get(convo_id, convo_id)
            with in_memory_chats_lock:
                if actual_cid not in in_memory_chats:
                    in_memory_chats[actual_cid] = []
                in_memory_chats[actual_cid].append({"role": "user", "content": user_msg})
                in_memory_chats[actual_cid].append({"role": "assistant", "content": "⏹️ **Prompt cancelled by user**"})
                cancelled_snapshot = list(in_memory_chats[actual_cid])
            project_id = clean_project_name(request_data.get("workspace") or "agy")
            persist_canonical_conversation(
                actual_cid,
                project_id,
                request_data.get("model", ""),
                request_data.get("provider", "agy"),
                cancelled_snapshot
            )
        finish_chat_task(task_id, "cancelled", {
            "status": "cancelled",
            "reply": "⏹️ **Prompt cancelled by user**",
            "conversation_id": convo_id
        })
    except Exception as e:
        if cancel_event.is_set():
            logging.info(f"Chat task {task_id} caught exception after cancel: {e}")
            finish_chat_task(task_id, "cancelled", {
                "status": "cancelled",
                "reply": "⏹️ **Prompt cancelled by user**",
                "conversation_id": request_data.get("conversation_id")
            })
            return
        logging.error(f"Chat task {task_id} failed: {e}")
        append_chat_task_event(task_id, "error", f"Task failed: {e}")
        finish_chat_task(task_id, "error", {
            "status": "error",
            "reply": f"❌ **Execution Error**: {str(e)}",
            "conversation_id": request_data.get("conversation_id")
        })
    finally:
        if slot_acquired:
            chat_task_semaphore.release()
        with chat_tasks_lock:
            task_rec = chat_tasks.get(task_id)
            session_key = task_rec.get("session_key", "") if task_rec else ""
        if session_key:
            release_session_lock(session_key, task_id=task_id)
        release_session_lock_by_task(task_id)
        chat_task_cancel_events.pop(task_id, None)
        with chat_task_active_procs_lock:
            chat_task_active_procs.pop(task_id, None)
        current_task_id_var.reset(token)


def _create_and_start_chat_task(
    request: ChatRequest,
    *,
    batch_id: Optional[str] = None,
    owner_label: str = "client",
) -> dict:
    task_id = uuid.uuid4().hex
    project_id = clean_project_name(request.workspace or "agy")
    session_key = _build_session_lock_key(project_id, request.conversation_id)
    if session_key:
        acquired = acquire_session_lock(
            session_key,
            workspace=project_id,
            conversation_id=request.conversation_id,
            task_id=task_id,
            owner=owner_label,
        )
        if not acquired:
            holder = get_session_lock_info(session_key) or {}
            holder_owner = holder.get("owner") or "another client"
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Session '{request.conversation_id}' in project '{project_id}' is "
                    f"currently busy processing a command ({holder_owner})."
                ),
            )

    cancel_event = threading.Event()
    chat_task_cancel_events[task_id] = cancel_event
    now_ts = datetime.datetime.now().timestamp()
    task_entry = {
        "task_id": task_id,
        "batch_id": batch_id,
        "session_key": session_key,
        "status": "running",
        "conversation_id": request.conversation_id,
        "message": request.message,
        "workspace": project_id,
        "model": request.model,
        "provider": request.provider,
        "effort": request.effort,
        "speed": request.speed,
        "thinking": request.thinking,
        "profile_id": request.profile_id,
        "events": [],
        "next_seq": 0,
        "result": None,
        "created_at": now_ts,
        "completed_at": None,
    }
    with chat_tasks_lock:
        chat_tasks[task_id] = task_entry
    thread = threading.Thread(
        target=run_chat_task,
        args=(task_id, request.model_dump() if hasattr(request, "model_dump") else request.dict()),
        daemon=True,
    )
    thread.start()
    return {
        "status": task_entry["status"],
        "task_id": task_id,
        "batch_id": batch_id,
        "workspace": project_id,
        "conversation_id": request.conversation_id,
    }


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest, req_raw: Request):
    verify_authorization(req_raw)
    verify_chat_model_request(request)
    return JSONResponse(content=build_chat_response(request))


@app.post("/api/chat-tasks")
async def start_chat_task_endpoint(request: ChatRequest, req_raw: Request):
    verify_authorization(req_raw)
    verify_chat_model_request(request)
    owner = req_raw.headers.get("X-Device-Alias") or (req_raw.client.host if req_raw.client else "client")
    started = _create_and_start_chat_task(request, owner_label=owner)
    return JSONResponse(content={"status": started["status"], "task_id": started["task_id"], "workspace": started["workspace"], "conversation_id": started["conversation_id"]})


@app.post("/api/chat-tasks/batch")
async def start_batch_chat_tasks_endpoint(request: BatchChatTaskRequest, req_raw: Request):
    verify_authorization(req_raw)
    if not (request.message or "").strip():
        raise HTTPException(status_code=422, detail="Prompt message cannot be empty")
    raw_workspaces = request.workspaces if isinstance(request.workspaces, list) else []
    deduped_projects: list[str] = []
    seen_casefold: set[str] = set()
    for raw_ws in raw_workspaces:
        if not isinstance(raw_ws, str) or not raw_ws.strip():
            continue
        cleaned = clean_project_name(raw_ws.strip())
        if not cleaned or cleaned.casefold() in seen_casefold:
            continue
        try:
            resolve_project_directory(cleaned)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        seen_casefold.add(cleaned.casefold())
        deduped_projects.append(cleaned)

    if not deduped_projects:
        raise HTTPException(status_code=422, detail="Select at least one valid project workspace")

    # Validate model & parameter capabilities once before spawning tasks
    probe_req = ChatRequest(
        message=request.message,
        model=request.model,
        workspace=deduped_projects[0],
        target=request.target,
        conversation_id="batch_probe",
        provider=request.provider,
        effort=request.effort,
        speed=request.speed,
        thinking=request.thinking,
        profile_id=request.profile_id,
    )
    verify_chat_model_request(probe_req)

    owner = req_raw.headers.get("X-Device-Alias") or (req_raw.client.host if req_raw.client else "client")
    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    convo_map = request.conversation_ids if isinstance(request.conversation_ids, dict) else {}

    # Pre-check that none of the explicitly requested conversations are already locked
    prepared_requests: list[ChatRequest] = []
    for proj in deduped_projects:
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "", proj)[:30] or "proj"
        supplied_cid = (convo_map.get(proj) or "").strip()
        convo_id = supplied_cid or f"temp_{safe_slug}_{uuid.uuid4().hex[:8]}"
        if supplied_cid:
            s_key = _build_session_lock_key(proj, supplied_cid)
            if s_key and get_session_lock_info(s_key):
                raise HTTPException(
                    status_code=409,
                    detail=f"Conversation '{supplied_cid}' in project '{proj}' is currently busy.",
                )
        prepared_requests.append(
            ChatRequest(
                message=request.message,
                model=request.model,
                workspace=proj,
                target=request.target,
                conversation_id=convo_id,
                provider=request.provider,
                effort=request.effort,
                speed=request.speed,
                thinking=request.thinking,
                profile_id=request.profile_id,
            )
        )

    started_tasks = [
        _create_and_start_chat_task(item_req, batch_id=batch_id, owner_label=owner)
        for item_req in prepared_requests
    ]
    return JSONResponse(
        content={
            "status": "running",
            "batch_id": batch_id,
            "count": len(started_tasks),
            "tasks": started_tasks,
        }
    )


@app.get("/api/chat-tasks")
async def list_chat_tasks_endpoint(
    request: Request,
    conversation_id: Optional[str] = None,
    workspace: Optional[str] = None,
    batch_id: Optional[str] = None,
    active_only: bool = True
):
    verify_authorization(request)
    normalized_workspace = clean_project_name(workspace) if workspace else None
    with chat_tasks_lock:
        tasks_list = []
        for tid, task in chat_tasks.items():
            if active_only and task.get("status") not in ("running", "queued"):
                continue
            if conversation_id and task.get("conversation_id") != conversation_id and task.get("resolved_conversation_id") != conversation_id:
                continue
            if normalized_workspace and clean_project_name(task.get("workspace") or "") != normalized_workspace and task.get("workspace") != workspace:
                continue
            if batch_id and task.get("batch_id") != batch_id:
                continue
            tasks_list.append({
                "task_id": tid,
                "batch_id": task.get("batch_id"),
                "status": task.get("status"),
                "conversation_id": task.get("resolved_conversation_id") or task.get("conversation_id"),
                "original_conversation_id": task.get("conversation_id"),
                "message": task.get("message"),
                "workspace": task.get("workspace"),
                "model": task.get("model"),
                "provider": task.get("provider"),
                "events": list(task.get("events", [])),
                "created_at": task.get("created_at"),
                "completed_at": task.get("completed_at"),
                "result": task.get("result")
            })
        return JSONResponse(content={"tasks": tasks_list})


@app.get("/api/chat-tasks/{task_id}")
async def get_chat_task_endpoint(task_id: str, request: Request, after: int = -1):
    verify_authorization(request)
    with chat_tasks_lock:
        task = chat_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        events = [event for event in task["events"] if event["seq"] > after]
        return JSONResponse(content={
            "task_id": task_id,
            "batch_id": task.get("batch_id"),
            "status": task["status"],
            "workspace": task.get("workspace"),
            "model": task.get("model"),
            "provider": task.get("provider"),
            "conversation_id": task.get("resolved_conversation_id") or task.get("conversation_id"),
            "original_conversation_id": task.get("conversation_id"),
            "message": task.get("message"),
            "events": events,
            "result": task["result"]
        })


@app.post("/api/chat-tasks/{task_id}/cancel")
async def cancel_chat_task_endpoint(task_id: str, request: Request):
    verify_authorization(request)
    result = cancel_chat_task(task_id)
    if not result.get("success") and result.get("error") == "not_found":
        raise HTTPException(status_code=404, detail="Task not found")
    return JSONResponse(content=result)


@app.post("/api/chat-tasks/cancel")
async def cancel_chat_task_by_body_endpoint(request: Request, body: Optional[CancelTaskRequest] = None):
    verify_authorization(request)
    tid = body.task_id if body else None
    cid = body.conversation_id if body else None
    ws = body.workspace if body else None
    bid = body.batch_id if body else None

    if tid:
        result = cancel_chat_task(tid)
        if not result.get("success") and result.get("error") == "not_found":
            raise HTTPException(status_code=404, detail="Task not found")
        return JSONResponse(content=result)

    if bid:
        with chat_tasks_lock:
            running_tids = [
                t_id for t_id, t in chat_tasks.items()
                if t.get("status") in ("running", "queued") and t.get("batch_id") == bid
            ]
        if not running_tids:
            return JSONResponse(content={"status": "not_running", "message": "No active running task for batch"})
        cancelled_tasks = [cancel_chat_task(t_id) for t_id in running_tids]
        return JSONResponse(content={"status": "cancelled", "cancelled_tasks": cancelled_tasks})

    if cid:
        with chat_tasks_lock:
            running_tids = [
                t_id for t_id, t in chat_tasks.items()
                if t.get("status") in ("running", "queued")
                and (t.get("conversation_id") == cid or t.get("resolved_conversation_id") == cid)
            ]
        if not running_tids:
            return JSONResponse(content={"status": "not_running", "message": "No active running task for conversation"})

        cancelled_tasks = [cancel_chat_task(t_id) for t_id in running_tids]
        return JSONResponse(content={"status": "cancelled", "cancelled_tasks": cancelled_tasks})

    if ws:
        norm_ws = clean_project_name(ws)
        with chat_tasks_lock:
            running_tids = [
                t_id for t_id, t in chat_tasks.items()
                if t.get("status") in ("running", "queued")
                and (clean_project_name(t.get("workspace") or "") == norm_ws or t.get("workspace") == ws)
            ]
        if not running_tids:
            return JSONResponse(content={"status": "not_running", "message": f"No active running task for workspace '{ws}'"})
        cancelled_tasks = [cancel_chat_task(t_id) for t_id in running_tids]
        return JSONResponse(content={"status": "cancelled", "cancelled_tasks": cancelled_tasks})

    with chat_tasks_lock:
        running_tids = [t_id for t_id, t in chat_tasks.items() if t.get("status") in ("running", "queued")]
    cancelled_tasks = [cancel_chat_task(t_id) for t_id in running_tids]
    return JSONResponse(content={"status": "cancelled", "cancelled_tasks": cancelled_tasks})


@app.post("/api/upload-media")
async def upload_media_endpoint(conversation_id: str, filename: str, request: Request):
    actual_cid = sanitize_conversation_id(_resolve_mapped_conversation_id(conversation_id))
    # Default to antigravity brain folder, fallback to kookai / kookai-cli
    folder = os.path.normpath(os.path.join(ANTIGRAVITY_CLI_DIR, "brain", actual_cid))
    try:
        if not os.path.exists(folder):
            folder = os.path.normpath(os.path.join(ANTIGRAVITY_DATA_DIR, "brain", actual_cid))
            if not os.path.exists(folder):
                folder = os.path.normpath(os.path.join(KOOKAI_CLI_DIR, "brain", actual_cid))
                if not os.path.exists(folder):
                    os.makedirs(folder, exist_ok=True)
    except (OSError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid upload path: {e}")
            
    # Save the file as media__<current_timestamp_millis>.<ext>, advancing millis
    # atomically on collision so rapid multi-image uploads never overwrite each other.
    safe_filename = os.path.basename(filename or "file.png")
    ext = os.path.splitext(safe_filename)[1] or ".png"
    if len(ext.encode("utf-8")) > 20 or "\x00" in ext:
        ext = ".png"
    millis = int(datetime.datetime.now().timestamp() * 1000)

    try:
        content = await request.body()
        target_filename = None
        target_path = None
        for offset in range(1000):
            candidate_name = f"media__{millis + offset}{ext}"
            candidate_path = os.path.join(folder, candidate_name)
            try:
                with open(candidate_path, "xb") as f:
                    f.write(content)
                target_filename = candidate_name
                target_path = candidate_path
                break
            except FileExistsError:
                continue
        if target_path is None or target_filename is None:
            raise HTTPException(status_code=500, detail="Could not allocate unique media filename")
        logging.info(f"Successfully uploaded media file: {target_path}")
        
        # Add to pending media list
        with pending_media_lock:
            if actual_cid not in pending_media:
                pending_media[actual_cid] = []
            pending_media[actual_cid].append(target_path)
        
        return JSONResponse(content={"status": "success", "filename": target_filename, "path": target_path})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {str(e)}")

_ANTIGRAVITY_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
_CACHED_AGY_OAUTH_CLIENTS: Optional[tuple[str, float, tuple[tuple[str, str], ...]]] = None


def _discover_antigravity_oauth_clients() -> tuple[tuple[str, str], ...]:
    """Extract embedded public desktop OAuth client pairs from the installed ``agy`` binary."""
    global _CACHED_AGY_OAUTH_CLIENTS
    import shutil
    import struct

    agy_bin = shutil.which("agy") or "/root/.local/bin/agy"
    if not (agy_bin and os.path.isfile(agy_bin)):
        local_bin = os.path.expanduser("~/.local/bin/agy")
        agy_bin = local_bin if os.path.isfile(local_bin) else ""
    if not agy_bin:
        return ()

    try:
        mtime = os.path.getmtime(agy_bin)
    except OSError:
        return ()

    if _CACHED_AGY_OAUTH_CLIENTS and _CACHED_AGY_OAUTH_CLIENTS[0] == agy_bin and _CACHED_AGY_OAUTH_CLIENTS[1] == mtime:
        return _CACHED_AGY_OAUTH_CLIENTS[2]

    cid_re = re.compile(rb"[0-9]{10,}-[a-z0-9]{20,}\.apps\.googleusercontent\.com")
    sec_prefix = b"GOCSPX-"
    sec_re = re.compile(rb"GOCSPX-[A-Za-z0-9_-]{20,40}")
    cids: list[str] = []
    secs: list[str] = []

    def _scan_buffer(buf: bytes) -> None:
        idx = 0
        while (pos := buf.find(b".apps.googleusercontent.com", idx)) != -1:
            m = cid_re.search(buf[max(0, pos - 80): pos + 30])
            if m:
                val = m.group(0).decode("ascii", errors="ignore")
                if val and val not in cids:
                    cids.append(val)
            idx = pos + 27
        idx = 0
        while (pos := buf.find(sec_prefix, idx)) != -1:
            m = sec_re.match(buf[pos: pos + 48])
            if m:
                val = m.group(0).decode("ascii", errors="ignore")
                if val and val not in secs:
                    secs.append(val)
            idx = pos + 7

    try:
        with open(agy_bin, "rb") as f:
            ehdr = f.read(64)
            scanned_elf = False
            if len(ehdr) == 64 and ehdr[:4] == b"\x7fELF" and ehdr[4] == 2:
                e_shoff = struct.unpack_from("<Q", ehdr, 40)[0]
                e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", ehdr, 58)
                if e_shoff and e_shentsize and e_shnum and e_shstrndx < e_shnum:
                    f.seek(e_shoff)
                    shdrs = f.read(e_shentsize * e_shnum)
                    str_off, str_size = struct.unpack_from("<QQ", shdrs, e_shstrndx * e_shentsize + 24)
                    f.seek(str_off)
                    shstr = f.read(min(str_size, 1024 * 1024))
                    for i in range(e_shnum):
                        base = i * e_shentsize
                        sh_name = struct.unpack_from("<I", shdrs, base)[0]
                        end = shstr.find(b"\x00", sh_name)
                        name = shstr[sh_name:end if end != -1 else sh_name]
                        if name == b".rodata":
                            off, sz = struct.unpack_from("<QQ", shdrs, base + 24)
                            if sz <= 64 * 1024 * 1024:
                                f.seek(off)
                                _scan_buffer(f.read(sz))
                                scanned_elf = True
                            break
            if not scanned_elf:
                f.seek(0)
                prev = b""
                while chunk := f.read(4 * 1024 * 1024):
                    _scan_buffer(prev + chunk)
                    prev = chunk[-256:]
    except Exception as exc:
        logging.debug("Could not inspect agy OAuth client metadata: %s", exc)
        return ()

    pairs: list[tuple[str, str]] = []
    if len(cids) == len(secs):
        pairs = list(zip(cids, secs))
    else:
        for cid in cids:
            for sec in secs:
                pairs.append((cid, sec))

    result = tuple(pairs)
    _CACHED_AGY_OAUTH_CLIENTS = (agy_bin, mtime, result)
    return result


def _decode_jwt_claims(jwt_token: Any) -> dict[str, Any]:
    if not jwt_token or not isinstance(jwt_token, str) or "." not in jwt_token:
        return {}
    parts = jwt_token.split(".")
    if len(parts) < 2:
        return {}
    try:
        import base64
        payload = parts[1]
        payload += "=" * ((4 - len(payload) % 4) % 4)
        decoded = base64.urlsafe_b64decode(payload.encode("utf-8")).decode("utf-8", errors="ignore")
        claims = json.loads(decoded)
        return claims if isinstance(claims, dict) else {}
    except Exception:
        return {}


def _extract_antigravity_token_email(data: Any) -> Optional[str]:
    if not isinstance(data, dict):
        return None
    token_info = data.get("token") if isinstance(data.get("token"), dict) else {}
    for candidate in (
        data.get("email"),
        data.get("id_token_email"),
        token_info.get("email"),
        token_info.get("id_token_email"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    id_token = data.get("id_token") or token_info.get("id_token")
    claims = _decode_jwt_claims(id_token)
    claim_email = claims.get("email")
    if isinstance(claim_email, str) and claim_email.strip():
        return claim_email.strip()
    return None


def refresh_antigravity_oauth_token(
    data: dict[str, Any],
    token_path: Optional[str] = None,
    timeout: float = 4.0,
) -> Optional[dict[str, Any]]:
    """Refresh an Antigravity OAuth token directly via Google's OAuth2 endpoint.

    Avoids spawning the 267MB ``agy`` CLI binary inside the 8s usage-limits budget.
    """
    import datetime

    if not isinstance(data, dict):
        return None
    token_info = data.get("token") if isinstance(data.get("token"), dict) else {}
    refresh_token = token_info.get("refresh_token") or data.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token.strip():
        return None
    refresh_token = refresh_token.strip()

    # Prefer explicit env override or the client_id matching existing id_token claims.
    candidates: list[tuple[str, str]] = []
    env_cid = os.environ.get("ANTIGRAVITY_OAUTH_CLIENT_ID", "").strip()
    env_sec = os.environ.get("ANTIGRAVITY_OAUTH_CLIENT_SECRET", "").strip()
    if env_cid and env_sec:
        candidates.append((env_cid, env_sec))

    discovered_clients = _discover_antigravity_oauth_clients()
    claims = _decode_jwt_claims(data.get("id_token") or token_info.get("id_token"))
    preferred_cid = str(claims.get("azp") or claims.get("aud") or "").strip()
    if preferred_cid:
        for pair in discovered_clients:
            if pair[0] == preferred_cid and pair not in candidates:
                candidates.append(pair)
    for pair in discovered_clients:
        if pair not in candidates:
            candidates.append(pair)

    for client_id, client_secret in candidates:
        form_body = urllib.parse.urlencode({
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }).encode("utf-8")
        req = urllib.request.Request(
            _ANTIGRAVITY_OAUTH_TOKEN_URL,
            data=form_body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    continue
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except urllib.error.HTTPError as exc:
            try:
                err_body = json.loads(exc.read().decode("utf-8", errors="ignore"))
            except Exception:
                err_body = {}
            err_code = str(err_body.get("error") or "").lower()
            if err_code in {"unauthorized_client", "invalid_client"}:
                continue
            logging.debug("Antigravity OAuth refresh HTTP %s (%s)", exc.code, err_code or exc)
            if preferred_cid and client_id == preferred_cid:
                break
            continue
        except Exception as exc:
            logging.debug("Antigravity OAuth direct refresh error: %s", exc)
            break

        new_access_token = payload.get("access_token") if isinstance(payload, dict) else None
        if not isinstance(new_access_token, str) or not new_access_token.strip():
            continue

        expires_in_raw = payload.get("expires_in", 3599)
        try:
            expires_in = max(60, int(expires_in_raw))
        except (TypeError, ValueError):
            expires_in = 3599
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        new_expiry = (now_utc + datetime.timedelta(seconds=expires_in)).isoformat()

        updated = dict(data)
        updated_token = dict(token_info)
        updated_token["access_token"] = new_access_token.strip()
        updated_token["expiry"] = new_expiry
        updated_token["expires_in"] = expires_in
        if payload.get("token_type"):
            updated_token["token_type"] = payload["token_type"]
        if isinstance(payload.get("refresh_token"), str) and payload["refresh_token"].strip():
            updated_token["refresh_token"] = payload["refresh_token"].strip()
        else:
            updated_token["refresh_token"] = refresh_token
        updated["token"] = updated_token

        if isinstance(payload.get("id_token"), str) and payload["id_token"].strip():
            updated["id_token"] = payload["id_token"].strip()
        refreshed_email = _extract_antigravity_token_email(updated)
        if refreshed_email and not updated.get("id_token_email"):
            updated["id_token_email"] = refreshed_email

        if token_path:
            try:
                os.makedirs(os.path.dirname(token_path), exist_ok=True)
                tmp_path = f"{token_path}.tmp.{os.getpid()}"
                with open(tmp_path, "w", encoding="utf-8") as tf:
                    json.dump(updated, tf, indent=2)
                if os.name != "nt":
                    try:
                        os.chmod(tmp_path, 0o600)
                    except OSError:
                        pass
                os.replace(tmp_path, token_path)
            except Exception as write_exc:
                logging.debug("Could not persist refreshed Antigravity token to %s: %s", token_path, write_exc)
        return updated

    return None


def fetch_antigravity_cloudcode_quota(profile_root: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Fetch live model quota directly from Google Cloud Code API using OAuth token."""
    import datetime
    import shutil
    import subprocess

    # Restrict credentials to the requested profile (or the current user's HOME).
    credential_root = profile_root or os.path.expanduser("~")
    candidates = [
        os.path.join(credential_root, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
        os.path.join(credential_root, ".gemini", "antigravity", "antigravity-oauth-token"),
        os.path.join(credential_root, ".gemini", "antigravity", "jetski-standalone-oauth-token"),
    ]

    token_path = None
    for p in candidates:
        if os.path.isfile(p):
            token_path = p
            break

    def _read_from_keyring() -> Optional[dict]:
        try:
            if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
                try:
                    uid = os.getuid()
                    user_bus = f"/run/user/{uid}/bus"
                    if os.path.exists(user_bus):
                        os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={user_bus}"
                except Exception:
                    pass
            if "/usr/lib/python3/dist-packages" not in sys.path:
                sys.path.append("/usr/lib/python3/dist-packages")
            import dbus
            bus = dbus.SessionBus()
            service = bus.get_object("org.freedesktop.secrets", "/org/freedesktop/secrets")
            ss_iface = dbus.Interface(service, "org.freedesktop.Secret.Service")
            session_path = ss_iface.OpenSession("plain", "")[1]
            unlocked, locked = ss_iface.SearchItems({"service": "gemini", "username": "antigravity"})
            items = list(unlocked) + list(locked)
            for item_path in items:
                item = bus.get_object("org.freedesktop.secrets", item_path)
                item_iface = dbus.Interface(item, "org.freedesktop.Secret.Item")
                secret = item_iface.GetSecret(session_path)
                kdata = json.loads(bytes(secret[2]).decode("utf-8"))
                if kdata.get("token", {}).get("access_token"):
                    try:
                        save_p = os.path.join(credential_root, ".gemini", "antigravity-cli", "antigravity-oauth-token")
                        os.makedirs(os.path.dirname(save_p), exist_ok=True)
                        with open(save_p, "w", encoding="utf-8") as sf:
                            json.dump(kdata, sf, indent=2)
                    except Exception:
                        pass
                    return kdata
        except Exception as kerr:
            logging.debug(f"Failed to read token from SecretService keyring: {kerr}")
        return None

    can_use_keyring = (not profile_root) or (
        os.path.normcase(os.path.realpath(profile_root))
        == os.path.normcase(os.path.realpath(os.path.expanduser("~")))
    )

    data = None
    from_host_keyring = False
    if token_path:
        try:
            with open(token_path, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
        except Exception:
            data = None

    if (not data or not (data.get("token") or {}).get("access_token")) and can_use_keyring:
        if os.name == "nt":
            data = read_windows_antigravity_credential()
            from_host_keyring = bool(data)
        elif sys.platform == "darwin":
            data = read_macos_antigravity_credential()
            from_host_keyring = bool(data)
        else:
            data = _read_from_keyring()
            if data and not token_path:
                token_path = os.path.join(credential_root, ".gemini", "antigravity-cli", "antigravity-oauth-token")

    if not data:
        return None

    token_info = data.get("token") or {}
    access_token = token_info.get("access_token")
    expiry_str = token_info.get("expiry")

    # If near expiry (< 3 min) or missing, refresh via agy CLI
    needs_refresh = False
    if expiry_str:
        try:
            exp_dt = datetime.datetime.fromisoformat(expiry_str)
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
            now_dt = datetime.datetime.now(datetime.timezone.utc)
            if (exp_dt - now_dt).total_seconds() < 180:
                needs_refresh = True
        except Exception:
            needs_refresh = True
    else:
        needs_refresh = True

    def _do_refresh() -> Optional[str]:
        nonlocal data, token_path
        save_target = None if (from_host_keyring and not token_path) else (
            token_path or os.path.join(
                credential_root, ".gemini", "antigravity-cli", "antigravity-oauth-token"
            )
        )
        # 1. Fast path: refresh OAuth token directly over HTTPS (<0.5s vs >15s CLI cold start).
        if isinstance(data, dict):
            refreshed_data = refresh_antigravity_oauth_token(data, token_path=save_target, timeout=4.0)
            if refreshed_data:
                data = refreshed_data
                if save_target:
                    token_path = save_target
                fresh = ((data.get("token") or {}).get("access_token") or "").strip()
                if fresh:
                    return fresh

        # 2. Fallback: invoke `agy models` only when direct OAuth refresh is unavailable.
        agy_cmd = shutil.which("agy") or resolve_managed_cli_executable("agy") or "/root/.local/bin/agy"
        if not (agy_cmd and os.path.isfile(agy_cmd)):
            local_app = os.path.expanduser("~/.local/bin/agy")
            if os.path.isfile(local_app):
                agy_cmd = local_app
        if agy_cmd and (shutil.which(agy_cmd) or os.path.isfile(agy_cmd)):
            env = os.environ.copy()
            if profile_root:
                env["HOME"] = profile_root
            if not env.get("DBUS_SESSION_BUS_ADDRESS"):
                try:
                    uid = os.getuid()
                    user_bus = f"/run/user/{uid}/bus"
                    if os.path.exists(user_bus):
                        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={user_bus}"
                except Exception:
                    pass
            try:
                subprocess.run([agy_cmd, "models"], env=env, timeout=5.5, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                kdata = None
                if can_use_keyring:
                    if os.name == "nt":
                        kdata = read_windows_antigravity_credential()
                    elif sys.platform == "darwin":
                        kdata = read_macos_antigravity_credential()
                    else:
                        kdata = _read_from_keyring()
                if kdata:
                    data = kdata
                    if not token_path and save_target:
                        token_path = save_target
                elif token_path and os.path.isfile(token_path):
                    with open(token_path, "r", encoding="utf-8", errors="ignore") as f:
                        data = json.load(f)
                return ((data or {}).get("token") or {}).get("access_token")
            except Exception:
                pass
        return None

    if needs_refresh or not access_token:
        fresh_tok = _do_refresh()
        if fresh_tok:
            access_token = fresh_tok

    if not access_token:
        return None

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "User-Agent": "antigravity/2.19.1",
    }

    quota_summary = None
    user_quota = None
    user_status = {}

    # Extract email from token metadata (email / id_token_email / JWT id_token)
    email = _extract_antigravity_token_email(data)

    # 1. RetrieveUserQuotaSummary
    try:
        req = urllib.request.Request(
            "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuotaSummary",
            data=json.dumps({}).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            if resp.status == 200:
                quota_summary = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            fresh_tok = _do_refresh()
            if fresh_tok:
                access_token = fresh_tok
                headers["Authorization"] = f"Bearer {access_token}"
                try:
                    req = urllib.request.Request(
                        "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuotaSummary",
                        data=json.dumps({}).encode("utf-8"),
                        headers=headers,
                    )
                    with urllib.request.urlopen(req, timeout=3.5) as resp:
                        if resp.status == 200:
                            quota_summary = json.loads(resp.read().decode("utf-8"))
                except Exception:
                    pass
        logging.debug(f"retrieveUserQuotaSummary error: {exc}")
    except Exception as exc:
        logging.debug(f"retrieveUserQuotaSummary error: {exc}")

    # 1b. Fallback: retrieveUserQuota if retrieveUserQuotaSummary omitted Gemini buckets
    parsed_summary = parse_antigravity_quota_summary(quota_summary)
    if not (parsed_summary["gemini"]["weekly"] or parsed_summary["gemini"]["hourly"]):
        try:
            req_uq = urllib.request.Request(
                "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
                data=json.dumps({}).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req_uq, timeout=3.5) as resp:
                if resp.status == 200:
                    user_quota = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                fresh_tok = _do_refresh()
                if fresh_tok:
                    access_token = fresh_tok
                    headers["Authorization"] = f"Bearer {access_token}"
                    try:
                        req_uq = urllib.request.Request(
                            "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
                            data=json.dumps({}).encode("utf-8"),
                            headers=headers,
                        )
                        with urllib.request.urlopen(req_uq, timeout=3.5) as resp:
                            if resp.status == 200:
                                user_quota = json.loads(resp.read().decode("utf-8"))
                    except Exception:
                        pass
            logging.debug(f"retrieveUserQuota error: {exc}")
        except Exception as exc:
            logging.debug(f"retrieveUserQuota error: {exc}")

    # 2. loadCodeAssist for user tier
    try:
        req = urllib.request.Request(
            "https://daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist",
            data=json.dumps({}).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            if resp.status == 200:
                ca_data = json.loads(resp.read().decode("utf-8"))
                paid_tier = ca_data.get("paidTier") or {}
                curr_tier = ca_data.get("currentTier") or {}
                tier_to_use = paid_tier if paid_tier.get("name") else curr_tier
                user_status = {
                    "userTier": tier_to_use,
                    "email": email,
                }
    except Exception as exc:
        logging.debug(f"loadCodeAssist error: {exc}")
        if email:
            user_status["email"] = email

    if quota_summary or user_quota or user_status:
        payload: dict[str, Any] = {
            "userStatus": user_status,
            "quotaSummary": quota_summary,
        }
        if user_quota:
            payload["userQuota"] = user_quota
        return payload
    return None

def fetch_antigravity_language_server_quota(profile_root: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Fetch live model quota status from Google Cloud Code API or Antigravity Language Server."""
    # 1. Try direct Cloud Code REST API first using OAuth token (for headless Linux/VPS or profiles)
    cloud_quota = None
    try:
        cloud_quota = fetch_antigravity_cloudcode_quota(profile_root)
        if cloud_quota and (
            (cloud_quota.get("quotaSummary") or {}).get("groups")
            or (cloud_quota.get("userQuota") or {}).get("buckets")
        ):
            return cloud_quota
    except Exception as exc:
        logging.debug(f"Direct Cloud Code quota fetch failed: {exc}")

    # 2. Fall back to local Language Server process scanner (for desktop IDE sessions)
    try:
        import psutil
        import ssl
        import urllib.request

        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            pname = (p.info.get("name") or "").lower()
            cmdline = p.info.get("cmdline") or []
            if "language_server" not in pname and not any("language_server" in str(arg).lower() for arg in cmdline):
                continue
            try:
                proc_env = psutil.Process(p.info["pid"]).environ()
                process_home = proc_env.get("HOME") or (proc_env.get("USERPROFILE") if os.name == "nt" else None)
                expected_home = profile_root or os.path.expanduser("~")
                if not process_home or os.path.normcase(os.path.realpath(process_home)) != os.path.normcase(os.path.realpath(expected_home)):
                    continue
            except (psutil.Error, OSError):
                continue
            csrf_token = None
            for i, arg in enumerate(cmdline):
                if arg == "--csrf_token" and i + 1 < len(cmdline):
                    csrf_token = cmdline[i + 1]
                    break
            if not csrf_token:
                continue

            try:
                proc = psutil.Process(p.info["pid"])
                conns = proc.net_connections()
            except Exception:
                conns = []

            ports_to_try = list(dict.fromkeys([c.laddr.port for c in conns if getattr(c, "status", None) == "LISTEN"]))

            for port in ports_to_try:
                for scheme in ["https", "http"]:
                    user_status = None
                    quota_summary = None

                    # 1. Try RetrieveUserQuotaSummary (gives explicit weekly & 5h buckets)
                    try:
                        url_quota = f"{scheme}://127.0.0.1:{port}/exa.language_server_pb.LanguageServerService/RetrieveUserQuotaSummary"
                        req_quota = urllib.request.Request(
                            url_quota,
                            data=json.dumps({"metadata": {"ide_name": "antigravity"}}).encode(),
                            headers={
                                "Content-Type": "application/json",
                                "X-Codeium-Csrf-Token": csrf_token,
                            },
                        )
                        with urllib.request.urlopen(req_quota, context=ctx, timeout=2) as resp:
                            if resp.status == 200:
                                q_data = json.loads(resp.read().decode())
                                quota_summary = q_data.get("response")
                    except Exception:
                        pass

                    # 2. Try GetUserStatus (gives user tier & plan name)
                    try:
                        url_user = f"{scheme}://127.0.0.1:{port}/exa.language_server_pb.LanguageServerService/GetUserStatus"
                        req_user = urllib.request.Request(
                            url_user,
                            data=json.dumps({"metadata": {"ide_name": "antigravity"}}).encode(),
                            headers={
                                "Content-Type": "application/json",
                                "X-Codeium-Csrf-Token": csrf_token,
                            },
                        )
                        with urllib.request.urlopen(req_user, context=ctx, timeout=2) as resp:
                            if resp.status == 200:
                                u_data = json.loads(resp.read().decode())
                                user_status = u_data.get("userStatus")
                    except Exception:
                        pass

                    expected_email = get_profile_oauth_email({"profile_root": profile_root}) if profile_root else None
                    if not expected_email and cloud_quota:
                        expected_email = (cloud_quota.get("userStatus") or {}).get("email")
                    actual_email = (user_status or {}).get("email") or (user_status or {}).get("userEmail")
                    if expected_email and str(actual_email or "").lower() != expected_email.lower():
                        continue
                    if quota_summary and quota_summary.get("groups"):
                        return {
                            "userStatus": user_status,
                            "quotaSummary": quota_summary,
                        }
    except Exception as exc:
        logging.debug(f"Could not query Antigravity LanguageServer: {exc}")
    return cloud_quota


def get_profile_oauth_email(profile: Optional[dict]) -> Optional[str]:
    """Extract oauth email associated with a profile, if available."""
    if not profile or not isinstance(profile, dict):
        return None
    if profile.get("email"):
        return str(profile["email"]).strip()
    profile_root = profile.get("profile_root")
    if not profile_root or not os.path.isdir(profile_root):
        return None

    # Check antigravity oauth token candidates in profile_root
    for token_file in antigravity_token_paths(profile_root):
        if os.path.isfile(token_file):
            try:
                with open(token_file, "r", encoding="utf-8", errors="ignore") as f:
                    data = json.load(f)
                extracted = _extract_antigravity_token_email(data)
                if extracted:
                    return extracted
            except Exception as exc:
                logging.debug("Could not parse profile oauth token %s: %s", token_file, exc)

    return None


PROVIDER_FETCH_TIMEOUT_SECONDS = 8.0
PROVIDER_USAGE_CACHE_TTL_SECONDS = 30.0

# Raw per-provider lookups are cached briefly so the web and mobile panels can
# poll without hammering provider APIs; the cache is keyed by the selected
# harness profile because that changes which sign-in each provider reads.
_provider_usage_cache: dict[str, Any] = {
    "timestamp": 0.0,
    "key": None,
    "raw": None,
    "paths": None,
}
_provider_usage_lock = asyncio.Lock()

USAGE_PROVIDER_CLIS = ("claude", "codex", "agy", "kimi", "grok", "muse", "deepseek", "zai")


def resolve_provider_account_paths(cli_id: str, target_profile: Optional[dict]) -> dict[str, Any]:
    """Pick which sign-in a provider's usage is read from.

    The explicitly selected harness profile wins when it belongs to this CLI;
    otherwise the CLI's default harness profile is used, and failing that the
    CLI's own login under the server user's HOME.
    """
    profile = None
    if target_profile and target_profile.get("cli_id") == cli_id:
        profile = target_profile
    else:
        try:
            profile = get_default_profile(cli_id)
        except Exception:
            profile = None
    if profile:
        return {
            "profile": profile,
            "profile_id": profile.get("id"),
            "home": profile.get("profile_root"),
            "config_dir": profile.get("config_dir"),
        }
    return {"profile": None, "profile_id": None, "home": None, "config_dir": None}


async def _fetch_provider_usage_raw(target_profile: Optional[dict]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Query every provider concurrently; each result is a dict or the exception it raised."""
    paths = {cli: resolve_provider_account_paths(cli, target_profile) for cli in USAGE_PROVIDER_CLIS}
    codex_env = None
    if paths["codex"]["config_dir"]:
        codex_env = {**os.environ, "CODEX_HOME": paths["codex"]["config_dir"]}

    jobs: dict[str, Any] = {
        "claude": lambda: fetch_claude_account_usage(home=paths["claude"]["home"], config_dir=paths["claude"]["config_dir"]),
        "codex": lambda: fetch_codex_account_status(timeout_seconds=6, env=codex_env),
        "antigravity": lambda: fetch_antigravity_language_server_quota(profile_root=paths["agy"]["home"]),
        "kimi": lambda: fetch_kimi_account_usage(home=paths["kimi"]["home"]),
        "grok": lambda: fetch_grok_account_usage(home=paths["grok"]["home"]),
        "muse": lambda: fetch_muse_account_status(home=paths["muse"]["home"]),
        "deepseek": lambda: fetch_deepseek_account_usage(home=paths["deepseek"]["home"]),
        "zai": lambda: fetch_zai_account_usage(home=paths["zai"]["home"]),
    }

    async def run(name: str, job: Any) -> Any:
        try:
            return await asyncio.wait_for(asyncio.to_thread(job), timeout=PROVIDER_FETCH_TIMEOUT_SECONDS)
        except asyncio.TimeoutError as exc:
            # asyncio.TimeoutError is the builtin TimeoutError on 3.11+, so a
            # provider's own timeout message (non-empty) is kept as-is.
            return TimeoutError(str(exc) or f"{name} usage lookup timed out after {PROVIDER_FETCH_TIMEOUT_SECONDS:.0f}s")
        except Exception as exc:  # reported per provider, never fatal for the panel
            return exc

    results = await asyncio.gather(*(run(name, job) for name, job in jobs.items()))
    return dict(zip(jobs.keys(), results)), paths


def _antigravity_user_status(antigravity_status: dict[str, Any]) -> dict[str, Any]:
    user_status = antigravity_status.get("userStatus")
    return user_status if isinstance(user_status, dict) else antigravity_status


def _antigravity_email(user_status: dict[str, Any]) -> Optional[str]:
    if not isinstance(user_status, dict):
        return None
    nested = user_status.get("user") if isinstance(user_status.get("user"), dict) else {}
    email = user_status.get("email") or user_status.get("userEmail") or nested.get("email")
    return str(email) if email else None


def _antigravity_plan_name(user_status: dict[str, Any]) -> Optional[str]:
    user_tier = user_status.get("userTier", {}) if isinstance(user_status, dict) else {}
    if not isinstance(user_tier, dict):
        return None
    tier_name = user_tier.get("name")
    if not tier_name and user_tier.get("id"):
        tier_id = str(user_tier.get("id")).lower()
        if "pro" in tier_id:
            tier_name = "Google AI Pro"
        elif "ultra" in tier_id:
            tier_name = "Google AI Ultra"
    return tier_name or None


@app.get("/api/usage-limits")
async def get_usage_limits(request: Request, profile_id: Optional[str] = None):
    """Live account usage for every model provider KookAI can route to.

    Each provider is read from the sign-in its own CLI stored (or from the
    selected harness profile). Nothing is estimated from local transcripts:
    a provider that is signed out or has no usage API reports that status.
    """
    verify_authorization(request)

    raw_prof_id = profile_id or request.query_params.get("profile_id")
    target_prof_id = raw_prof_id.strip() if isinstance(raw_prof_id, str) else None
    if target_prof_id and target_prof_id.lower() in ("null", "undefined", "none", "", "default"):
        target_prof_id = None

    target_profile = None
    if target_prof_id:
        target_profile = get_profile(target_prof_id)
        if not target_profile:
            raise HTTPException(status_code=404, detail="Usage profile not found")

    force_refresh = (
        request.query_params.get("refresh", "").lower() in ("true", "1")
        or request.query_params.get("force_refresh", "").lower() in ("true", "1")
    )
    is_testing = hasattr(subprocess.run, "mock_calls") or ("pytest" in sys.modules) or ("unittest" in sys.modules)
    cache_key = target_profile.get("id") if target_profile else None

    def cache_is_valid() -> bool:
        return (
            not is_testing
            and not force_refresh
            and _provider_usage_cache["raw"] is not None
            and _provider_usage_cache["key"] == cache_key
            and (time.time() - _provider_usage_cache["timestamp"] < PROVIDER_USAGE_CACHE_TTL_SECONDS)
        )

    if cache_is_valid():
        raw, paths = _provider_usage_cache["raw"], _provider_usage_cache["paths"]
    else:
        async with _provider_usage_lock:
            if cache_is_valid():
                raw, paths = _provider_usage_cache["raw"], _provider_usage_cache["paths"]
            else:
                raw, paths = await _fetch_provider_usage_raw(target_profile)
                has_transient_error = (
                    any(isinstance(v, BaseException) for v in raw.values())
                    or (antigravity_signed_in(paths["agy"]["home"]) and not isinstance(raw.get("antigravity"), dict))
                    or (isinstance(raw.get("codex"), dict) and raw["codex"].get("ok") is False)
                )
                if not is_testing and not has_transient_error:
                    _provider_usage_cache["timestamp"] = time.time()
                    _provider_usage_cache["key"] = cache_key
                    _provider_usage_cache["raw"] = raw
                    _provider_usage_cache["paths"] = paths

    now_ts = time.time()
    providers: dict[str, dict[str, Any]] = {}

    # --- Claude Code: live Anthropic account usage, else the CLI's last report.
    claude_raw = raw.get("claude")
    if isinstance(claude_raw, dict):
        claude_provider = claude_raw
    else:
        logging.error("Claude account usage lookup failed: %s", claude_raw)
        claude_provider = build_provider(
            "claude", STATUS_UNAVAILABLE, "anthropic_oauth_usage",
            description=f"Claude usage lookup failed: {claude_raw}",
        )
    claude_snapshot = get_claude_rate_limits_snapshot(paths["claude"]["profile_id"])
    if claude_provider.get("status") != "ok" and claude_snapshot:
        cli_view = build_claude_rate_limits(claude_snapshot, now_ts)
        if cli_view.get("available"):
            claude_provider = provider_from_claude_cli_snapshot(
                cli_view,
                reason=claude_provider.get("description"),
                account=claude_provider.get("account"),
            )
    providers["claude"] = claude_provider

    # --- Codex: signed-in ChatGPT account + rate limits from the local app-server.
    codex_raw = raw.get("codex")
    if not isinstance(codex_raw, dict):
        logging.error("Codex account status lookup failed: %s", codex_raw)
    providers["codex"] = build_codex_provider(
        codex_raw if isinstance(codex_raw, dict) else None,
        error=None if isinstance(codex_raw, dict) else str(codex_raw),
    )

    # --- Antigravity: Google Cloud Code quota for the Antigravity sign-in.
    agy_raw = raw.get("antigravity")
    agy_error: Optional[str] = None
    antigravity_status: Optional[dict[str, Any]] = None
    if isinstance(agy_raw, dict):
        antigravity_status = agy_raw
    elif agy_raw is not None:
        agy_error = str(agy_raw)
        logging.debug("Antigravity quota lookup failed: %s", agy_raw)

    agy_profile = paths["agy"]["profile"]
    agy_profile_email = get_profile_oauth_email(agy_profile) if agy_profile else None
    agy_email: Optional[str] = None
    plan_name: Optional[str] = None
    if antigravity_status:
        user_status = _antigravity_user_status(antigravity_status)
        agy_email = _antigravity_email(user_status)
        if agy_profile_email and agy_profile_email.lower() != str(agy_email or "").lower():
            logging.info(
                "Antigravity language server email (%s) does not match profile email (%s); ignoring language server quota.",
                agy_email, agy_profile_email,
            )
            antigravity_status = None
            agy_email = None
            agy_error = "the Antigravity sign-in on this host belongs to a different account than the selected profile"
        else:
            plan_name = _antigravity_plan_name(user_status)

    gemini_provider, agy_claude_provider, agy_buckets = build_antigravity_providers(
        antigravity_status,
        signed_in=antigravity_signed_in(paths["agy"]["home"]),
        plan_name=plan_name,
        email=agy_email,
        error=agy_error,
    )
    providers["antigravity"] = gemini_provider
    providers["antigravity_claude"] = agy_claude_provider

    # --- Kimi, Grok, Muse, DeepSeek, Z.ai: their fetchers already return provider entries.
    for key in ("kimi", "grok", "muse", "deepseek", "zai"):
        value = raw.get(key)
        if isinstance(value, dict):
            providers[key] = value
        else:
            logging.error("%s usage lookup failed: %s", PROVIDER_NAMES.get(key, key), value)
            providers[key] = build_provider(
                key, STATUS_UNAVAILABLE, "lookup_failed",
                description=f"{PROVIDER_NAMES.get(key, key)} usage lookup failed: {value}",
            )

    # ------------------------------------------------------------------
    # Legacy top-level fields (older mobile builds read these directly).
    # ------------------------------------------------------------------
    gemini_weekly_bucket = agy_buckets["gemini"]["weekly"]
    gemini_hourly_bucket = agy_buckets["gemini"]["hourly"]
    claude_weekly_bucket = agy_buckets["claude"]["weekly"]
    claude_hourly_bucket = agy_buckets["claude"]["hourly"]

    result_data: dict[str, Any] = {
        "geminiWeeklyPercent": gemini_weekly_bucket["usedPercent"] if gemini_weekly_bucket else None,
        "geminiHourlyPercent": gemini_hourly_bucket["usedPercent"] if gemini_hourly_bucket else None,
        "claudeWeeklyPercent": None,
        "claudeHourlyPercent": None,
        "gptWeeklyPercent": None,
        "gptHourlyPercent": None,
        "xaiWeeklyPercent": None,
        "xaiHourlyPercent": None,
        "geminiWeeklyUsed": None,
        "geminiWeeklyLimit": None,
        "geminiHourlyUsed": None,
        "geminiHourlyLimit": None,
        "claudeWeeklyUsed": None,
        "claudeWeeklyLimit": None,
        "claudeHourlyUsed": None,
        "claudeHourlyLimit": None,
        "gptWeeklyUsed": None,
        "gptWeeklyLimit": None,
        "gptHourlyUsed": None,
        "gptHourlyLimit": None,
        "xaiWeeklyUsed": None,
        "xaiWeeklyLimit": None,
        "xaiHourlyUsed": None,
        "xaiHourlyLimit": None,
        "geminiRateLimits": None,
        "claudeRateLimits": None,
        "antigravityClaudeRateLimits": None,
        "codexRateLimits": None,
        "codexUsageNote": (
            "Codex GPT models use your ChatGPT/Codex account rate limit, read live from the local "
            "Codex app-server (the same numbers Codex itself shows)."
        ),
        "geminiUsageNote": (
            "Gemini quota is read live from Google's Cloud Code quota API for the Antigravity sign-in on this host."
        ),
        "claudeUsageNote": (
            "Claude account limits are read live from Anthropic's usage API for the Claude Code sign-in on this host "
            "(the same numbers as /usage in Claude Code)."
        ),
        "xaiUsageNote": providers["grok"].get("description")
        or "Grok Build does not expose account usage outside its own TUI.",
        "antigravityPlan": plan_name,
        "providers": providers,
        "providerOrder": list(PROVIDER_ORDER),
        "generatedAt": datetime.datetime.fromtimestamp(now_ts, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "targetProfileId": cache_key,
    }

    if gemini_weekly_bucket or gemini_hourly_bucket:
        primary_gemini = gemini_hourly_bucket or gemini_weekly_bucket
        result_data["geminiRateLimits"] = {
            "available": True,
            "source": "antigravity",
            "planName": plan_name,
            "weekly": gemini_weekly_bucket,
            "hourly": gemini_hourly_bucket,
            "usedPercent": primary_gemini.get("usedPercent", 0.0),
            "remainingPercent": primary_gemini.get("remainingPercent", 100.0),
            "resetTime": primary_gemini.get("resetTime"),
            "description": primary_gemini.get("description"),
        }
    else:
        result_data["geminiRateLimits"] = {
            "available": False,
            "source": "unavailable",
            "status": gemini_provider.get("status"),
            "planName": plan_name,
            "weekly": None,
            "hourly": None,
            "usedPercent": None,
            "remainingPercent": None,
            "description": gemini_provider.get("description")
            or "Quota unavailable. Open Antigravity to check your account limits.",
        }

    # This Antigravity group meters Claude/GPT models served through Antigravity,
    # not the Anthropic account behind the Claude Code CLI.
    if claude_weekly_bucket or claude_hourly_bucket:
        primary_claude = claude_hourly_bucket or claude_weekly_bucket
        result_data["antigravityClaudeRateLimits"] = {
            "available": True,
            "source": "antigravity",
            "planName": plan_name,
            "weekly": claude_weekly_bucket,
            "hourly": claude_hourly_bucket,
            "usedPercent": primary_claude.get("usedPercent", 0.0),
            "remainingPercent": primary_claude.get("remainingPercent", 100.0),
            "resetTime": primary_claude.get("resetTime"),
            "description": primary_claude.get("description"),
        }

    result_data["claudeRateLimits"] = {
        "available": claude_provider.get("available", False),
        "source": claude_provider.get("source"),
        "status": claude_provider.get("status"),
        "limitStatus": claude_provider.get("limitStatus"),
        "weekly": claude_provider.get("weekly"),
        "hourly": claude_provider.get("hourly"),
        "usedPercent": claude_provider.get("usedPercent"),
        "remainingPercent": claude_provider.get("remainingPercent"),
        "resetTime": claude_provider.get("resetTime"),
        "observedAt": claude_provider.get("observedAt") or claude_provider.get("fetchedAt"),
        "description": claude_provider.get("description"),
        "account": claude_provider.get("account"),
        "windows": claude_provider.get("windows", []),
    }
    for period, window in (("Weekly", claude_provider.get("weekly")), ("Hourly", claude_provider.get("hourly"))):
        used_pct = window["usedPercent"] if window else None
        result_data[f"claude{period}Percent"] = used_pct
        result_data[f"claude{period}Used"] = used_pct
        result_data[f"claude{period}Limit"] = 100 if window else None

    codex_rate_limits = None
    if providers["codex"].get("status") == "ok" and isinstance(codex_raw, dict):
        codex_rate_limits = codex_raw.get("rateLimits") if isinstance(codex_raw.get("rateLimits"), dict) else None
    if codex_rate_limits:
        codex_rate_limits = {**codex_rate_limits, "account": providers["codex"].get("account")}
        result_data["codexRateLimits"] = codex_rate_limits
        primary = codex_rate_limits.get("primary") or {}
        secondary = codex_rate_limits.get("secondary") or {}
        if isinstance(primary.get("usedPercent"), int):
            result_data["gptWeeklyPercent"] = float(primary["usedPercent"])
            result_data["gptWeeklyUsed"] = primary["usedPercent"]
            result_data["gptWeeklyLimit"] = 100
        if isinstance(secondary.get("usedPercent"), int):
            result_data["gptHourlyPercent"] = float(secondary["usedPercent"])
            result_data["gptHourlyUsed"] = secondary["usedPercent"]
            result_data["gptHourlyLimit"] = 100

    return JSONResponse(content=result_data)

def _strip_file_uri_prefix(path: str) -> str:
    """Strip a ``file://`` URI prefix and Windows leading slash if present."""
    value = (path or "").strip()
    if value.startswith("file://"):
        value = value[7:]
        if os.name == "nt" and len(value) >= 3 and value.startswith("/") and value[1].isalpha() and value[2] == ":":
            value = value[1:]
    return value


def _is_path_within_root(resolved_path: str, root: str) -> bool:
    """Return True if ``resolved_path`` sits inside ``root`` (cross-drive safe)."""
    try:
        norm_path = os.path.normcase(resolved_path)
        norm_root = os.path.normcase(os.path.realpath(os.path.abspath(root)))
        return os.path.commonpath([norm_path, norm_root]) == norm_root
    except ValueError:
        return False


def _to_local_file_uri(path: str) -> str:
    """Convert a local filesystem path into a canonical ``file:///`` URI."""
    return Path(os.path.abspath(path)).as_uri()


def is_allowed_media_path(path: str) -> Optional[str]:
    decoded_path = _strip_file_uri_prefix(urllib.parse.unquote(path))
    if not decoded_path:
        return None
    resolved_path = os.path.realpath(os.path.abspath(decoded_path))
    allowed_roots = [
        APP_DIR,
        *ALL_ANTIGRAVITY_CLI_DIRS,
        ANTIGRAVITY_DATA_DIR,
        ANTIGRAVITY_CLI_DIR,
        KOOKAI_CLI_DIR,
        *PROJECTS_ROOTS,
        *(entry["path"] for entry in _load_custom_projects()),
    ]
    # AiPassport artifacts are normally under the configured Desktop/project
    # roots. Keep media serving local and reject traversal/symlink escapes.
    if os.environ.get("AIPASS_ARTIFACT_DIR"):
        allowed_roots.append(os.environ["AIPASS_ARTIFACT_DIR"])
    is_allowed = any(_is_path_within_root(resolved_path, root) for root in allowed_roots if root)
    if not is_allowed or not os.path.isfile(resolved_path):
        return None
    return resolved_path


_MARKDOWN_LINK_DESTINATION_RE = re.compile(
    r"(?P<prefix>!?\[[^\]]*\]\()(?P<destination><[^>\r\n]*>|[^)\s]+)(?P<suffix>\))"
)


def _local_media_url(destination: str) -> Optional[str]:
    """Convert a host-side filesystem destination to the media API URL.

    Model responses frequently include either ``file:///root/...`` or a raw
    absolute path. Android cannot read the host filesystem directly, so these
    destinations need to be served through ``/api/media``. Unknown or
    disallowed paths are left untouched by the caller.
    """
    value = (destination or "").strip()
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1].strip()

    value = _strip_file_uri_prefix(value)

    # Upgrade media links saved before the extension-preserving endpoint was
    # introduced. Keeping the filename in the URL path lets Android players
    # identify MP4 files without guessing from a query parameter.
    if value.startswith("/api/media?"):
        parsed = urllib.parse.urlsplit(value)
        media_path = urllib.parse.parse_qs(parsed.query).get("path", [None])[0]
        resolved = is_allowed_media_path(media_path) if media_path else None
        if not resolved:
            return None
        filename = urllib.parse.quote(os.path.basename(resolved), safe="")
        return f"/api/media/{filename}?{parsed.query}"

    is_windows_abs = len(value) >= 3 and value[0].isalpha() and value[1] == ":" and value[2] in ("/", "\\")
    if not (is_windows_abs or os.path.isabs(value) or value.startswith("/")) or value.startswith("//"):
        return None

    resolved = is_allowed_media_path(value)
    if not resolved:
        return None
    filename = urllib.parse.quote(os.path.basename(resolved), safe="")
    return f"/api/media/{filename}?path={urllib.parse.quote(resolved, safe='')}"


def rewrite_local_media_links(reply: str) -> str:
    """Rewrite local image/video Markdown destinations for web and mobile."""
    if not isinstance(reply, str) or not reply:
        return reply

    def replace_markdown(match: re.Match[str]) -> str:
        destination = match.group("destination")
        rewritten = _local_media_url(destination)
        if not rewritten:
            return match.group(0)
        return f"{match.group('prefix')}{rewritten}{match.group('suffix')}"

    rewritten = _MARKDOWN_LINK_DESTINATION_RE.sub(replace_markdown, reply)

    # Also handle a bare file URI emitted outside Markdown. Restrict the
    # replacement to a path-shaped token and preserve surrounding punctuation.
    bare_file_uri_re = re.compile(r"file:///[^\s)\]>]+")

    def replace_bare_file_uri(match: re.Match[str]) -> str:
        return _local_media_url(match.group(0)) or match.group(0)

    return bare_file_uri_re.sub(replace_bare_file_uri, rewritten)


_AUDIO_MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".weba": "audio/webm",
}


@app.get("/api/media")
async def get_media(path: str, request: Request):
    verify_authorization(request)
    resolved_path = is_allowed_media_path(path)
    if not resolved_path:
        raise HTTPException(status_code=404, detail="Media file not found")
    ext = os.path.splitext(resolved_path)[1].lower()
    return FileResponse(resolved_path, media_type=_AUDIO_MEDIA_TYPES.get(ext))


@app.get("/api/media/{filename}")
async def get_named_media(filename: str, path: str, request: Request):
    """Serve media from a URL whose path retains the file extension.

    Android media players can misclassify extensionless endpoints even when
    the real filename appears in a query parameter. The filename is cosmetic;
    the validated ``path`` remains the only source used to locate the file.
    """
    return await get_media(path, request)

# Serve static files
app.mount("/", StaticFiles(directory="static", html=True), name="static")

def _is_tcp_port_bindable(host: str = "0.0.0.0", port: int = 8080) -> bool:
    """Return False immediately if `host:port` is already occupied, before spawning tunnels."""
    import socket as _socket

    sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    try:
        if hasattr(_socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(_socket.SOL_SOCKET, _socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


if __name__ == "__main__":
    if not AGY_RELOAD and not _is_tcp_port_bindable("0.0.0.0", 8080):
        logging.error(
            "Port 8080 is already in use (another KookAI server is already running on http://127.0.0.1:8080). "
            "Run run_server.bat to replace the running instance, or stop the existing process first."
        )
        raise SystemExit(1)
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=AGY_RELOAD)
