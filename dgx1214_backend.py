"""Optional KookAI-owned local endpoint for the DGX Spark DeepSeek 1214 model.

``DeepSeek-V4.1-Flash-1214`` is served on the DGX head loopback
(``127.0.0.1:8888``) and is only reachable from the KookAI host through an SSH
forward. The DGX 1214 desktop launcher opens a tunnel on a fixed port, but that
tunnel lives only while the desktop harness is open. To let KookAI mobile use
the model independently, this module owns its own tunnel:

* it uses the same verified key auth and ``known_hosts`` file as the launcher
  (``BatchMode=yes``, ``StrictHostKeyChecking=yes``; no password, no new secret);
* the remote command mirrors the launcher: require the install status to end
  with ``ready``, print the API key, then keep the session open;
* the API key is held in process memory only, never logged, never returned by
  an API, and never written to disk;
* the forward listens on an ephemeral loopback port so it never collides with
  the launcher's ``18888`` or a stale tunnel from a previous server run;
* an authenticated ``GET /v1/models`` health check must advertise the expected
  model id before the endpoint is advertised to clients;
* when the SSH process dies or the configuration changes, the manager
  reconnects with backoff (1, 2, 4, 8, 15 s cap); when disabled it disconnects
  and idles. Closing stdin makes the remote ``cat`` exit, so no tunnel survives
  the KookAI process.

Models are exposed through the existing ``local`` catalog provider (tagged with
a non-secret ``local_endpoint: "dgx1214"`` field), so installed mobile clients
can list and chat with the model without a catalog schema change.

All configuration is environment driven so the module is testable without real
SSH or network access; see ``tests/test_dgx1214_backend.py``.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from typing import Any, Optional

from local_backend import clear_discovery_cache, discover_local_models

LOCAL_ENDPOINT_ID = "dgx1214"
MODEL_ID = "DeepSeek-V4.1-Flash-1214"

ENV_ENABLED = "KOOKAI_DGX1214_ENABLED"
ENV_SSH_HOST = "KOOKAI_DGX1214_SSH_HOST"
ENV_KNOWN_HOSTS = "KOOKAI_DGX1214_KNOWN_HOSTS"
ENV_REMOTE_API = "KOOKAI_DGX1214_REMOTE_API"
ENV_REMOTE_STATE_DIR = "KOOKAI_DGX1214_REMOTE_STATE_DIR"
ENV_MODEL = "KOOKAI_DGX1214_MODEL"
ENV_LOCAL_PORT = "KOOKAI_DGX1214_LOCAL_PORT"
ENV_API_KEY = "KOOKAI_DGX1214_API_KEY"
ENV_SSH_EXECUTABLE = "KOOKAI_DGX1214_SSH"
ENV_DSH_OVERRIDE_PREFIX = "KOOKAI_DGX1214_DSH_"

DEFAULT_REMOTE_API = "127.0.0.1:8888"
DEFAULT_REMOTE_STATE_DIR = "~/dgx1214-run"
DEFAULT_LOCAL_PORT = 0

TRUTHY_VALUES = {"1", "true", "yes", "on"}
API_KEY_PATTERN = re.compile(r"^sk-tf-[A-Za-z0-9_-]{20,128}$")
API_KEY_REDACT_PATTERN = re.compile(r"sk-tf-[A-Za-z0-9_-]{20,128}")
STATE_DIR_PATTERN = re.compile(r"^[A-Za-z0-9_./~-]+$")

TUNNEL_CONNECT_TIMEOUT_SECONDS = 7
HEALTH_TIMEOUT_SECONDS = 4.0
HEALTH_RETRY_SECONDS = 8.0
BACKOFF_INITIAL_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 15.0
MANAGER_POLL_SECONDS = 1.0

# Settings for the DeepSeek Harness overlay generated for this endpoint. They
# mirror the verified DGX cluster harness configuration
# (%LOCALAPPDATA%\KookAI\DGX1214\cluster.patch.yml) and intentionally override
# the generic KOOKAI_DSH_* values that are tuned for the primary (Qwen4) server.
DSH_DEFAULTS: dict[str, str] = {
    "KOOKAI_DSH_THINKING_FORMAT": "chat-template",
    "KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY": "enable_thinking",
    "KOOKAI_DSH_CONTEXT_WINDOW": "1048576",
    "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "32768",
    "KOOKAI_DSH_TIMEOUT_MS": "2400000",
    "KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS": "1800000",
    "KOOKAI_DSH_CACHE_RETENTION": "long",
    "KOOKAI_DSH_RETRY_MAX_RETRIES": "2",
    "KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES": "41943040",
    "KOOKAI_DSH_MAX_REQUEST_IMAGES": "50",
    "KOOKAI_DSH_LITE_HARNESS": "0",
}

_transport_lock = threading.RLock()
_state_lock = threading.RLock()
_manager_lock = threading.Lock()

_stop_event: Optional[threading.Event] = None
_manager_thread: Optional[threading.Thread] = None
_manager_started = False
_atexit_registered = False

_proc: Optional[subprocess.Popen] = None
_pid: Optional[int] = None
_key = ""
_base_url = ""
_connected = False
_connected_signature: Optional[tuple[Any, ...]] = None
_last_error = ""
_ready_event = threading.Event()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, "") or "").strip() or default


def enabled() -> bool:
    """Return True only when the endpoint is switched on and has an SSH host."""
    return _env(ENV_ENABLED).lower() in TRUTHY_VALUES and bool(_env(ENV_SSH_HOST))


def ssh_host() -> str:
    return _env(ENV_SSH_HOST)


def known_hosts_path() -> str:
    configured = _env(ENV_KNOWN_HOSTS)
    if configured:
        return os.path.expanduser(configured)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(
            os.path.expanduser("~"), ".local", "share"
        )
    return os.path.join(base, "KookAI", "DGX1214", "known_hosts")


def remote_api() -> str:
    return _env(ENV_REMOTE_API, DEFAULT_REMOTE_API)


def remote_state_dir() -> str:
    return _env(ENV_REMOTE_STATE_DIR, DEFAULT_REMOTE_STATE_DIR).rstrip("/") or DEFAULT_REMOTE_STATE_DIR


def expected_model_id() -> str:
    return _env(ENV_MODEL, MODEL_ID)


def local_port_setting() -> int:
    raw = _env(ENV_LOCAL_PORT)
    if not raw:
        return DEFAULT_LOCAL_PORT
    try:
        port = int(raw)
    except ValueError:
        return DEFAULT_LOCAL_PORT
    return port if 0 <= port <= 65535 else DEFAULT_LOCAL_PORT


def api_key_override() -> str:
    return _env(ENV_API_KEY)


def ssh_executable() -> str:
    configured = _env(ENV_SSH_EXECUTABLE)
    if configured:
        return os.path.expanduser(configured)
    if os.name == "nt":
        candidate = os.path.join(
            os.environ.get("WINDIR", r"C:\Windows"),
            "System32",
            "OpenSSH",
            "ssh.exe",
        )
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("ssh") or "ssh"


def _config_signature() -> tuple[Any, ...]:
    override = api_key_override()
    override_digest = hashlib.sha256(override.encode("utf-8")).hexdigest() if override else ""
    return (
        ssh_host(),
        known_hosts_path(),
        remote_api(),
        remote_state_dir(),
        expected_model_id(),
        local_port_setting(),
        override_digest,
    )


# ---------------------------------------------------------------------------
# Tunnel construction / health
# ---------------------------------------------------------------------------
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


def remote_command() -> str:
    """Return the remote command run over SSH to obtain the key and hold the tunnel."""
    if api_key_override():
        return "exec cat >/dev/null"
    state_dir = remote_state_dir()
    if not STATE_DIR_PATTERN.match(state_dir):
        raise ValueError(
            "KOOKAI_DGX1214_REMOTE_STATE_DIR contains unsupported characters"
        )
    return (
        f"grep -q ' ready$' {state_dir}/install.status "
        f"&& cat {state_dir}/state/api-key "
        "&& exec cat >/dev/null"
    )


def build_ssh_command(local_port: int) -> list[str]:
    """Build the SSH forward command; mirrors the launcher's verified options."""
    return [
        ssh_executable(),
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={known_hosts_path()}",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={TUNNEL_CONNECT_TIMEOUT_SECONDS}",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        f"127.0.0.1:{local_port}:{remote_api()}",
        ssh_host(),
        remote_command(),
    ]


def allocate_local_port() -> int:
    """Pick a free loopback port so the tunnel never collides with the launcher."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def spawn_ssh_process(command: list[str]) -> subprocess.Popen:
    """Spawn the SSH forward with hidden console and piped stdio."""
    kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    kwargs.update(_hidden_subprocess_kwargs())
    return subprocess.Popen(command, **kwargs)


def probe_models(base_url: str, api_key: str, timeout: float = HEALTH_TIMEOUT_SECONDS) -> dict:
    """Authenticated GET /v1/models behind the tunnel (never uses an HTTP proxy)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with opener.open(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, dict):
        raise ValueError("DGX model endpoint returned an invalid model list")
    return payload


def _redact(text: str) -> str:
    return API_KEY_REDACT_PATTERN.sub("sk-tf-[redacted]", text or "")


def _sanitize_error(error: Any) -> str:
    clean = _redact(str(error or "")).replace("\r", " ").replace("\n", " ").strip()
    return clean[:320] or "unknown error"


def _read_key_from_process(proc: subprocess.Popen, timeout: float) -> str:
    """Read the first stdout line (the API key) without blocking forever."""
    holder: dict[str, Any] = {}

    def reader() -> None:
        try:
            stream = proc.stdout
            raw = stream.readline() if stream is not None else b""
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            holder["line"] = raw
        except Exception as exc:  # pragma: no cover - defensive
            holder["error"] = exc

    reader_thread = threading.Thread(target=reader, name="dgx1214-ssh-key", daemon=True)
    reader_thread.start()
    reader_thread.join(timeout)
    if reader_thread.is_alive():
        raise TimeoutError("timed out waiting for the DGX API key over SSH")
    if "error" in holder:
        raise RuntimeError(f"could not read the DGX API key: {holder['error']}")
    line = str(holder.get("line", "") or "").strip()
    if not line:
        raise RuntimeError("SSH tunnel closed before returning the DGX API key")
    return line


def _start_stderr_drain(proc: subprocess.Popen) -> threading.Thread:
    """Drain stderr so a verbose SSH error can never deadlock the tunnel."""
    tail: list[str] = []
    proc._kookai_stderr_tail = tail  # type: ignore[attr-defined]

    def drain() -> None:
        try:
            stream = proc.stderr
            if stream is None:
                return
            while True:
                raw = stream.readline()
                if not raw:
                    break
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                text = raw.strip()
                if text:
                    tail.append(text)
                    del tail[:-8]
        except Exception:  # pragma: no cover - defensive
            pass

    thread = threading.Thread(target=drain, name="dgx1214-ssh-stderr", daemon=True)
    proc._kookai_stderr_thread = thread  # type: ignore[attr-defined]
    thread.start()
    return thread


def _stderr_tail(proc: Optional[subprocess.Popen]) -> str:
    if proc is None:
        return ""
    tail = getattr(proc, "_kookai_stderr_tail", None) or []
    return " | ".join(tail)[-400:]


def _terminate_process(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
    except Exception:
        pass
    thread = getattr(proc, "_kookai_stderr_thread", None)
    if thread is not None:
        try:
            thread.join(timeout=0.5)
        except Exception:
            pass


def _reset_state(*, error: Optional[str] = None) -> Optional[subprocess.Popen]:
    """Clear the connected state under the state lock and return the old process."""
    global _proc, _pid, _key, _base_url, _connected, _connected_signature, _last_error
    with _state_lock:
        proc = _proc
        _proc = None
        _pid = None
        _key = ""
        _base_url = ""
        _connected = False
        _connected_signature = None
        _ready_event.clear()
        if error is not None:
            _last_error = error
        return proc


def _disconnect() -> None:
    proc = _reset_state()
    _terminate_process(proc)


def _kill_current_process() -> None:
    proc = _reset_state()
    _terminate_process(proc)


def _connect_once() -> bool:
    """Spawn the tunnel, read the key, health-check the model, publish state."""
    global _proc, _pid, _key, _base_url, _connected, _connected_signature, _last_error

    signature = _config_signature()
    key_override = api_key_override()
    local_port = local_port_setting() or allocate_local_port()
    proc: Optional[subprocess.Popen] = None
    try:
        command = build_ssh_command(local_port)
        proc = spawn_ssh_process(command)
        with _state_lock:
            _proc = proc
            _pid = getattr(proc, "pid", None)
            _connected = False
            _ready_event.clear()
        _start_stderr_drain(proc)

        key = key_override or _read_key_from_process(
            proc, timeout=TUNNEL_CONNECT_TIMEOUT_SECONDS + 8.0
        )
        if not API_KEY_PATTERN.fullmatch(key):
            raise ValueError(
                "DGX API key did not match the expected sk-tf-... format"
            )

        base_url = f"http://127.0.0.1:{local_port}/v1"
        deadline = time.monotonic() + HEALTH_RETRY_SECONDS
        last_health_error: Optional[Exception] = None
        while True:
            try:
                payload = probe_models(base_url, key)
                model_ids = [
                    str(entry.get("id"))
                    for entry in (payload.get("data") or [])
                    if isinstance(entry, dict)
                ]
                if expected_model_id() not in model_ids:
                    raise RuntimeError(
                        f"DGX endpoint did not advertise expected model {expected_model_id()!r}"
                    )
                break
            except Exception as exc:
                last_health_error = exc
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)

        with _state_lock:
            # A concurrent stop_manager()/disable may have killed the process.
            if proc.poll() is not None:
                raise RuntimeError("SSH tunnel exited while the DGX endpoint was being verified")
            _proc = proc
            _pid = getattr(proc, "pid", None)
            _key = key
            _base_url = base_url
            _connected = True
            _connected_signature = signature
            _last_error = ""
            _ready_event.set()
        logging.info(
            "DGX 1214 tunnel connected on %s (ssh pid=%s, model=%s)",
            base_url,
            getattr(proc, "pid", "?"),
            expected_model_id(),
        )
        return True
    except Exception as exc:
        stderr_tail = _stderr_tail(proc)
        if proc is not None:
            _terminate_process(proc)
            stderr_tail = stderr_tail or _stderr_tail(proc)
        message = _sanitize_error(str(exc) or type(exc).__name__)
        if stderr_tail:
            message = f"{message} | ssh: {_sanitize_error(stderr_tail)}"
        _reset_state(error=message)
        logging.warning("DGX 1214 tunnel connection failed: %s", message)
        return False


# ---------------------------------------------------------------------------
# Manager thread
# ---------------------------------------------------------------------------
def _register_atexit() -> None:
    global _atexit_registered
    if _atexit_registered:
        return
    _atexit_registered = True
    atexit.register(stop_manager)


def start_manager() -> None:
    """Start the background tunnel manager (idempotent; no-op when disabled)."""
    global _stop_event, _manager_thread, _manager_started
    if not enabled():
        return
    with _manager_lock:
        if (
            _manager_started
            and _manager_thread is not None
            and _manager_thread.is_alive()
        ):
            return
        stop_event = threading.Event()
        thread = threading.Thread(
            target=_manager_loop,
            args=(stop_event,),
            name="dgx1214-tunnel-manager",
            daemon=True,
        )
        _stop_event = stop_event
        _manager_thread = thread
        _manager_started = True
        _register_atexit()
        thread.start()


def stop_manager() -> None:
    """Stop the manager thread and tear down the tunnel (safe to call repeatedly)."""
    global _stop_event, _manager_thread, _manager_started
    with _manager_lock:
        stop_event = _stop_event
        thread = _manager_thread
        _stop_event = None
        _manager_thread = None
        _manager_started = False
    if stop_event is not None:
        stop_event.set()
    _kill_current_process()
    if thread is not None and thread is not threading.current_thread():
        try:
            thread.join(timeout=3.0)
        except Exception:
            pass


def _manager_loop(stop_event: threading.Event) -> None:
    backoff = BACKOFF_INITIAL_SECONDS
    while not stop_event.is_set():
        if not enabled():
            _disconnect()
            stop_event.wait(MANAGER_POLL_SECONDS)
            continue

        signature = _config_signature()
        with _state_lock:
            connected = _connected
            proc = _proc
            connected_signature = _connected_signature

        if (
            connected
            and proc is not None
            and proc.poll() is None
            and connected_signature == signature
        ):
            stop_event.wait(MANAGER_POLL_SECONDS)
            continue

        with _transport_lock:
            if stop_event.is_set():
                break
            if not enabled():
                continue
            with _state_lock:
                still_connected = (
                    _connected
                    and _proc is not None
                    and _proc.poll() is None
                    and _connected_signature == signature
                )
            if not still_connected:
                _disconnect()
                ok = _connect_once()
            else:
                ok = True

        if not ok:
            stop_event.wait(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX_SECONDS)
            continue

        backoff = BACKOFF_INITIAL_SECONDS
        while not stop_event.is_set():
            if not enabled():
                break
            if _config_signature() != _connected_signature:
                break
            with _state_lock:
                proc = _proc
            if proc is None or proc.poll() is not None:
                break
            stop_event.wait(MANAGER_POLL_SECONDS)
        _disconnect()
        stop_event.wait(0.5)


# ---------------------------------------------------------------------------
# Public API used by main.py / tests
# ---------------------------------------------------------------------------
def get_connection(wait_seconds: float = 0.0) -> Optional[tuple[str, str]]:
    """Return ``(base_url, api_key)`` for a live, verified tunnel, else ``None``.

    The manager thread owns connection attempts; this waits at most
    ``wait_seconds`` for an in-progress attempt instead of spawning one itself.
    """
    if not enabled():
        return None
    start_manager()
    if wait_seconds and wait_seconds > 0:
        _ready_event.wait(wait_seconds)
    with _state_lock:
        proc = _proc
        if _connected and proc is not None and proc.poll() is None:
            return (_base_url, _key)
    return None


def dgx1214_connection(wait_seconds: float = 3.0) -> Optional[tuple[str, str]]:
    """Public alias used by main.py routing (returns ``None`` when unavailable)."""
    return get_connection(wait_seconds)


def discover_models(force: bool = False, wait_seconds: float = 0.0) -> list[dict]:
    """Return local catalog entries served by the DGX endpoint.

    Never raises: a disabled/unreachable tunnel simply yields ``[]`` so the
    primary local endpoint and cloud providers keep working.
    """
    if not enabled():
        return []
    connection = get_connection(wait_seconds)
    if not connection:
        return []
    base_url, api_key = connection
    try:
        models = discover_local_models(
            force=force,
            base_url=base_url,
            api_key=api_key,
            endpoint=LOCAL_ENDPOINT_ID,
        )
    except Exception as exc:
        logging.warning("DGX 1214 model discovery failed: %s", _sanitize_error(str(exc)))
        return []
    result: list[dict] = []
    for model in models or ():
        if not isinstance(model, dict):
            continue
        item = dict(model)
        description = str(item.get("description") or "")
        if "DGX Spark" not in description:
            if "Local LLM" in description:
                item["description"] = description.replace(
                    "Local LLM", "Local LLM · DGX Spark ×2", 1
                )
            else:
                item["description"] = "Local LLM · DGX Spark ×2"
        result.append(item)
    return result


def notify_env_changed() -> None:
    """Forget cached discovery after a local ``.env`` reload.

    The manager notices config signature changes on its own (including being
    disabled) and reconnects or idles accordingly.
    """
    try:
        clear_discovery_cache()
    except Exception:
        pass


def _dsh_override_key(generic_key: str) -> str:
    # KOOKAI_DSH_<suffix> -> KOOKAI_DGX1214_DSH_<suffix>
    return ENV_DSH_OVERRIDE_PREFIX + generic_key.removeprefix("KOOKAI_DSH_")


def dsh_env(base: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build the DeepSeek Harness settings env for the DGX endpoint.

    The DGX profile defaults always win over generic ``KOOKAI_DSH_*`` values in
    ``base`` (which are tuned for the primary endpoint). A matching
    ``KOOKAI_DGX1214_DSH_*`` key overrides a default or any other harness
    setting; generic settings without a DGX default (reasoning effort,
    compaction, tool pruning, vision/thinking overrides) are inherited.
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


def tunnel_status() -> dict[str, Any]:
    """Non-secret tunnel diagnostics for logs and tests (never includes the key)."""
    with _state_lock:
        proc = _proc
        return {
            "enabled": enabled(),
            "connected": bool(_connected and proc is not None and proc.poll() is None),
            "base_url": _base_url if _connected else "",
            "pid": _pid,
            "model": expected_model_id(),
            "ssh_host": ssh_host(),
            "last_error": _last_error,
        }
