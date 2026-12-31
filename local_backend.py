"""Chat with a running Exo or OpenAI-compatible local inference server.

Discovery is a runtime overlay: it never downloads or starts a model, and never
writes machine-specific model IDs into the shared catalog.
"""
from __future__ import annotations

import contextvars
import copy
import hashlib
import http.client
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.parse
from typing import Any, Optional

from response_metrics import build_response_metrics, extract_usage_token_counts

_cache_lock = threading.Lock()
_cache = {}
_UNSET = object()
_last_local_metrics_var: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "_last_local_metrics_var", default=None
)


def clear_last_local_metrics() -> None:
    _last_local_metrics_var.set(None)


def get_last_local_metrics() -> Optional[dict[str, Any]]:
    metrics = _last_local_metrics_var.get()
    return dict(metrics) if isinstance(metrics, dict) else None


class LocalRequestCancelled(Exception):
    pass


class _LocalStreamOptionsUnsupported(RuntimeError):
    pass


class LocalContextLengthExceeded(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: Optional[int] = None,
        max_context: Optional[int] = None,
    ):
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.max_context = max_context


_CONTEXT_ERROR_CODES = {"context_length_exceeded", "exceed_context_size_error"}
_CONTEXT_ERROR_PHRASES = (
    "context window",
    "maximum context length",
    "context_length_exceeded",
    "exceeds the available context size",
    "prompt is too long",
    "reduce the length of the messages",
)
_VELTRA_CTX_RE = re.compile(
    r"\bprompt is (\d+) tokens\b.*?\b(\d+)-token context window\b",
    re.IGNORECASE,
)
_OPENAI_MAX_CTX_RE = re.compile(
    r"\bmaximum context length is (\d+) tokens\b.*?\b(\d+) tokens\b",
    re.IGNORECASE,
)


def _positive_int(value) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _classify_http_error(status: int, raw_body: bytes) -> RuntimeError:
    """Map known structured error responses without echoing raw upstream text."""
    default_error = RuntimeError(
        f"Local LLM returned HTTP {status}; check the model is running"
    )
    if not raw_body:
        return default_error
    try:
        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
    except (ValueError, TypeError):
        return default_error
    if not isinstance(parsed, dict):
        return default_error
    err_obj = parsed.get("error")
    if not isinstance(err_obj, dict):
        err_obj = parsed

    code = str(err_obj.get("code") or "").strip().lower()
    err_type = str(err_obj.get("type") or "").strip().lower()
    msg = str(err_obj.get("message") or "")
    msg_lower = msg.lower()

    is_context_error = (
        code in _CONTEXT_ERROR_CODES
        or err_type in _CONTEXT_ERROR_CODES
        or (status == 400 and any(phrase in msg_lower for phrase in _CONTEXT_ERROR_PHRASES))
    )
    if not is_context_error:
        if status in {400, 422} and "stream_options" in msg_lower:
            return _LocalStreamOptionsUnsupported(
                f"Local LLM returned HTTP {status}; check the model is running"
            )
        return default_error

    prompt_tokens = _positive_int(err_obj.get("n_prompt_tokens"))
    max_context = _positive_int(err_obj.get("n_ctx"))
    if prompt_tokens is None or max_context is None:
        m = _VELTRA_CTX_RE.search(msg)
        if m:
            prompt_tokens = int(m.group(1))
            max_context = int(m.group(2))
        else:
            m2 = _OPENAI_MAX_CTX_RE.search(msg)
            if m2:
                max_context = int(m2.group(1))
                prompt_tokens = int(m2.group(2))

    if prompt_tokens and max_context:
        clean_msg = (
            f"Local LLM prompt exceeded the model context window "
            f"({prompt_tokens} > {max_context} tokens); shorten the message or start a new chat"
        )
    else:
        clean_msg = (
            "Local LLM prompt exceeded the model context window; "
            "shorten the message or start a new chat"
        )
    return LocalContextLengthExceeded(
        clean_msg,
        prompt_tokens=prompt_tokens,
        max_context=max_context,
    )


def _drop_oldest_history_messages(messages: list) -> Optional[list]:
    """Drop at least the oldest half of non-system prior turns, preserving role order."""
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    sys_end = 0
    while (
        sys_end < len(messages)
        and isinstance(messages[sys_end], dict)
        and messages[sys_end].get("role") == "system"
    ):
        sys_end += 1
    if len(messages) - sys_end < 2:
        return None
    last_msg = messages[-1]
    if not isinstance(last_msg, dict) or last_msg.get("role") != "user":
        return None
    middle = messages[sys_end:-1]
    if not middle:
        return None
    drop_count = max(1, (len(middle) + 1) // 2)
    remaining = middle[drop_count:]
    while remaining and (
        not isinstance(remaining[0], dict) or remaining[0].get("role") != "user"
    ):
        remaining = remaining[1:]
    if len(remaining) == len(middle):
        return None
    return list(messages[:sys_end]) + list(remaining) + [last_msg]


def normalize_base_url(raw_url: str) -> str:
    url = str(raw_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("KOOKAI_LOCAL_LLM_URL must be an http(s) API URL without credentials or query parameters")
    return url if parsed.path.endswith("/v1") else url + "/v1"


def _env_local_base_url() -> str:
    return normalize_base_url(os.environ.get("KOOKAI_LOCAL_LLM_URL", "http://127.0.0.1:52415/v1"))


def base_url():
    return _env_local_base_url()


def clear_discovery_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _request(path, payload=None, cancel_event=None, *, base_url=None, api_key=_UNSET, extra_headers=None):
    """Yield decoded SSE events or one JSON response; close on cancellation.

    ``base_url``/``api_key`` select a non-default local endpoint (the DGX 1214
    tunnel); when omitted the KOOKAI_LOCAL_LLM_* environment values are used,
    preserving the primary endpoint's behavior.
    """
    resolved_base_url = (
        normalize_base_url(base_url) if base_url is not None else _env_local_base_url()
    )
    url = urllib.parse.urlsplit(resolved_base_url)
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    is_loopback_probe = payload is None and (url.hostname or "").lower() in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    conn = cls(url.hostname, url.port, timeout=0.35 if is_loopback_probe else 5)
    finished = threading.Event()

    def check_cancel():
        if cancel_event and cancel_event.is_set():
            raise LocalRequestCancelled("Local generation cancelled")

    def watch_cancel():
        while not finished.wait(0.1):
            if cancel_event.is_set():
                sock = conn.sock
                if sock:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                    if os.name == "nt":
                        # On Windows, http.client holds _io_refs via makefile(), so
                        # sock.close() alone does not abort a blocked recv().
                        try:
                            sock._real_close()
                        except (AttributeError, OSError):
                            pass
                return

    watcher = None
    try:
        check_cancel()
        conn.connect()
        conn.sock.settimeout(120 if payload is not None else 5)
        if cancel_event:
            watcher = threading.Thread(target=watch_cancel, daemon=True)
            watcher.start()
        headers = {"Content-Type": "application/json"}
        if api_key is _UNSET:
            key = os.environ.get("KOOKAI_LOCAL_LLM_API_KEY", "").strip()
        else:
            key = str(api_key or "").strip()
        if key:
            headers["Authorization"] = "Bearer " + key
        if isinstance(extra_headers, dict):
            for hk, hv in extra_headers.items():
                if isinstance(hk, str) and isinstance(hv, str) and hk.strip() and hv.strip():
                    headers[hk.strip()] = hv.strip()
        request_path = path if path.startswith("/") else url.path + "/" + path
        conn.request("POST" if payload is not None else "GET", request_path,
                     json.dumps(payload).encode() if payload is not None else None, headers)
        response = conn.getresponse()
        check_cancel()
        if response.status >= 400:
            # Do not forward arbitrary server bodies (which may contain secrets).
            raw_err = response.read(4096)
            raise _classify_http_error(response.status, raw_err)
        if "text/event-stream" not in response.getheader("Content-Type", ""):
            yield json.loads(response.read())
            check_cancel()
            return
        data = []
        while True:
            check_cancel()
            raw = response.readline()
            if not raw:
                if data:
                    raise RuntimeError("Local LLM stream ended mid-event")
                break
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                event = "\n".join(data)
                data = []
                if event == "[DONE]":
                    return
                yield json.loads(event)
    except Exception:
        check_cancel()
        raise
    finally:
        finished.set()
        conn.close()
        if watcher:
            watcher.join(timeout=0.2)


def resolve_local_vision_override(env: Optional[dict[str, str]] = None) -> Optional[bool]:
    source_env = env if env is not None else os.environ
    raw = str(source_env.get("KOOKAI_LOCAL_VISION", "") or "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


def resolve_local_thinking_override(env: Optional[dict[str, str]] = None) -> Optional[bool]:
    source_env = env if env is not None else os.environ
    raw = str(source_env.get("KOOKAI_LOCAL_THINKING", "") or "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


def model_id_suggests_vision(raw_id: str) -> bool:
    return bool(
        re.search(
            r"(?:^|[-_/:\.])(vision|vl|vlm|llava|pixtral|internvl|minicpm-v)(?:$|[-_/:\.\d])",
            (raw_id or "").lower(),
        )
    )


def model_id_suggests_thinking(raw_id: str) -> bool:
    return bool(
        re.search(
            r"(?:^|[-_/:\.])(deepseek-v4|deepseek-r1|deepseek-reasoner|qwq|qwen4)(?:$|[-_/:\.\d])",
            (raw_id or "").lower(),
        )
    )


def _detect_local_vision(
    raw_id: str,
    entry_caps,
    ollama_caps_set: set[str],
    entry: Optional[dict] = None,
    llamacpp_props: Optional[dict] = None,
) -> bool:
    override = resolve_local_vision_override()
    if override is not None:
        return override
    normalized_entry_caps = {str(c).strip().lower() for c in (entry_caps or []) if isinstance(c, str)}
    if "vision" in normalized_entry_caps or "image" in normalized_entry_caps:
        return True
    if isinstance(entry, dict):
        if entry.get("vision") is True:
            return True
        top_modalities = entry.get("input_modalities")
        if isinstance(top_modalities, list):
            normalized_top = {
                str(m).strip().lower() for m in top_modalities if isinstance(m, str)
            }
            if "vision" in normalized_top or "image" in normalized_top:
                return True
        arch = entry.get("architecture")
        input_modalities = arch.get("input_modalities") if isinstance(arch, dict) else None
        if isinstance(input_modalities, list):
            normalized_modalities = {
                str(m).strip().lower() for m in input_modalities if isinstance(m, str)
            }
            if "vision" in normalized_modalities or "image" in normalized_modalities:
                return True
    if isinstance(llamacpp_props, dict):
        modalities = llamacpp_props.get("modalities")
        if isinstance(modalities, dict) and modalities.get("vision") is True:
            return True
    normalized_ollama_caps = {str(c).strip().lower() for c in (ollama_caps_set or set()) if isinstance(c, str)}
    if "vision" in normalized_ollama_caps:
        return True
    return model_id_suggests_vision(raw_id)


def _detect_local_thinking(
    raw_id: str,
    entry: dict,
    entry_caps,
    ollama_caps_set: set[str],
    llamacpp_props: Optional[dict] = None,
) -> bool:
    override = resolve_local_thinking_override()
    if override is not None:
        return override
    if entry.get("owned_by") == "exo" and "thinking_toggle" in (entry_caps or []):
        return True
    if entry.get("owned_by") == "llamacpp" and isinstance(llamacpp_props, dict):
        chat_template_caps = llamacpp_props.get("chat_template_caps")
        if isinstance(chat_template_caps, dict) and chat_template_caps.get("supports_reasoning_effort") is True:
            return True
    if "thinking" in (ollama_caps_set or set()):
        return True
    if isinstance(entry, dict):
        reasoning = entry.get("reasoning")
        if isinstance(reasoning, dict):
            if reasoning.get("thinks") is True:
                return True
            for efforts_key in ("supported_efforts", "efforts"):
                efforts_val = reasoning.get(efforts_key)
                if isinstance(efforts_val, list) and efforts_val:
                    return True
    return model_id_suggests_thinking(raw_id)


def _local_model_description():
    try:
        from claude_backend import should_use_claude_local_harness

        if should_use_claude_local_harness():
            return "Local LLM • Claude Code harness • workspace tools"
    except Exception:
        pass
    try:
        from dsh_backend import should_use_dsh_harness

        if should_use_dsh_harness():
            return "Local LLM • DeepSeek Harness • workspace tools"
    except Exception:
        pass
    try:
        from qwen_backend import should_use_qwen_harness

        if should_use_qwen_harness():
            return "Local LLM • Qwen Code harness • workspace tools"
    except Exception:
        pass
    return "Local LLM chat • running server • no workspace tools"


def discover_local_models(force=False, *, base_url=None, api_key=_UNSET, endpoint="primary"):
    """Discover running local models for one endpoint.

    ``endpoint`` tags each model with a non-secret ``local_endpoint`` value so
    chat routing can pick the right base URL/key. Primary callers keep the
    environment-driven ``KOOKAI_LOCAL_LLM_*`` behavior and call ``_request``
    with no extra keyword arguments; non-default endpoints (the DGX 1214
    tunnel) pass an explicit URL and key.
    """
    explicit_endpoint = base_url is not None or api_key is not _UNSET
    url = normalize_base_url(base_url) if base_url is not None else _env_local_base_url()
    cache_key = (endpoint, url)

    def request_endpoint(path):
        if explicit_endpoint:
            return _request(path, base_url=url, api_key=api_key)
        return _request(path)

    with _cache_lock:
        cached = _cache.get(cache_key)
        if not force and cached and time.monotonic() - cached[0] < 10:
            result = copy.deepcopy(cached[1])
            desc = _local_model_description()
            for model in result:
                model["description"] = desc
            return result
        models = []
        try:
            payload = next(request_endpoint("models"))
            entries = payload.get("data", []) if isinstance(payload, dict) else payload
            if not isinstance(entries, list):
                raise ValueError("Invalid local model list")
            if any(m.get("owned_by") == "exo" for m in entries if isinstance(m, dict)):
                state = next(request_endpoint("/state"))
                running = set()
                instances = state.get("instances", {}) if isinstance(state, dict) else {}
                if not isinstance(instances, dict):
                    instances = {}
                for wrapper in instances.values():
                    if not isinstance(wrapper, dict):
                        continue
                    for instance in wrapper.values():
                        if isinstance(instance, dict):
                            assignments = instance.get("shardAssignments", {})
                            model_id = assignments.get("modelId") if isinstance(assignments, dict) else None
                            if isinstance(model_id, str):
                                running.add(model_id)
                entries = [m for m in entries if isinstance(m, dict) and m.get("id") in running]
            ollama_caps = {}
            if any(m.get("owned_by") == "library" for m in entries if isinstance(m, dict)):
                try:
                    tags_payload = next(request_endpoint("/api/tags"))
                    tag_models = tags_payload.get("models", []) if isinstance(tags_payload, dict) else []
                    if isinstance(tag_models, list):
                        for tag_entry in tag_models:
                            if not isinstance(tag_entry, dict):
                                continue
                            caps_set = {
                                c for c in (tag_entry.get("capabilities") or [])
                                if isinstance(c, str)
                            }
                            for key in (tag_entry.get("name"), tag_entry.get("model")):
                                if isinstance(key, str) and key:
                                    ollama_caps[key] = caps_set
                except (OSError, ValueError, RuntimeError, http.client.HTTPException, StopIteration):
                    pass
            llamacpp_props = {}
            if any(m.get("owned_by") == "llamacpp" for m in entries if isinstance(m, dict)):
                try:
                    props_payload = next(request_endpoint("/props"))
                    if isinstance(props_payload, dict):
                        llamacpp_props = props_payload
                except (OSError, ValueError, RuntimeError, http.client.HTTPException, StopIteration):
                    pass
            # Deduplicate local/-prefixed root targets when the same server also
            # advertises a clean short alias pointing to that root (e.g. Splash
            # returns both `local/Qwen4-35B-A3B` and `Qwen4-35B-A3B` with
            # `root: "local/Qwen4-35B-A3B"`).
            entry_ids = {
                e.get("id")
                for e in entries
                if isinstance(e, dict) and isinstance(e.get("id"), str) and e.get("id")
            }
            redundant_root_ids = {
                e.get("root")
                for e in entries
                if isinstance(e, dict)
                and isinstance(e.get("id"), str)
                and isinstance(e.get("root"), str)
                and e.get("root") in entry_ids
                and e.get("root") != e.get("id")
                and e.get("root").startswith("local/")
                and e.get("id") == e.get("root").removeprefix("local/")
            }
            seen = set()
            desc = _local_model_description()
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                raw_id = entry.get("id")
                if (
                    not isinstance(raw_id, str)
                    or not raw_id
                    or len(raw_id) > 150
                    or any(ord(c) < 32 for c in raw_id)
                    or raw_id in seen
                    or raw_id in redundant_root_ids
                ):
                    continue
                seen.add(raw_id)
                digest = hashlib.sha256(raw_id.encode()).hexdigest()[:12]
                caps = entry.get("capabilities") or []
                entry_llamacpp_props = llamacpp_props if entry.get("owned_by") == "llamacpp" else None
                display_name = entry.get("name")
                if raw_id.startswith("local:") and isinstance(display_name, str) and display_name.strip():
                    model_label = display_name.strip()[:100] + " (Local)"
                else:
                    model_label = raw_id[:100] + " (Local)"
                models.append({
                    "id": "local-" + digest,
                    "label": model_label,
                    "description": desc,
                    "provider": "local", "cli_model": "local/" + raw_id,
                    "badge": "Local", "usage_bucket": "local", "enabled": True,
                    "local_endpoint": endpoint,
                    "capabilities": {"effort": [], "speed": [],
                                     "thinking": _detect_local_thinking(raw_id, entry, caps, ollama_caps.get(raw_id, set()), llamacpp_props=entry_llamacpp_props),
                                     "thinking_required": False,
                                     "vision": _detect_local_vision(raw_id, caps, ollama_caps.get(raw_id, set()), entry=entry, llamacpp_props=entry_llamacpp_props)},
                })
        except (OSError, ValueError, RuntimeError, http.client.HTTPException):
            models = []
        _cache[cache_key] = (time.monotonic(), models)
        result = copy.deepcopy(models)
        desc = _local_model_description()
        for model in result:
            model["description"] = desc
        return result


def complete_local(model, messages, *, thinking=False, progress_callback=None, cancel_event=None, max_tokens=4096, base_url=None, api_key=_UNSET, metrics_out=None, session_id=None):
    clear_last_local_metrics()
    if isinstance(metrics_out, dict):
        metrics_out.clear()
    explicit_endpoint = base_url is not None or api_key is not _UNSET
    clean_sid = "".join(ch for ch in str(session_id or "").strip() if 32 <= ord(ch) < 127)[:128]
    affinity_kw = {"extra_headers": {"X-Session-Id": clean_sid}} if clean_sid else {}
    attempt_messages = list(messages) if isinstance(messages, list) else messages
    include_stream_options = True
    effective_max_tokens = (
        max(max_tokens, 16384)
        if (thinking and model.get("local_endpoint") == "occ4b")
        else max_tokens
    )
    while True:
        payload = {"model": model["cli_model"].removeprefix("local/"),
                   "messages": attempt_messages, "stream": True, "max_tokens": effective_max_tokens}
        if include_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if model["capabilities"]["thinking"]:
            payload["enable_thinking"] = thinking
            if model.get("local_endpoint") == "occ4b":
                payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        req_start_ts = time.monotonic()
        first_token_ts: Optional[float] = None
        last_token_ts: Optional[float] = None
        last_usage: Optional[dict[str, Any]] = None
        last_timings: Optional[dict[str, Any]] = None
        if explicit_endpoint:
            events = _request("chat/completions", payload, cancel_event, base_url=base_url, api_key=api_key, **affinity_kw)
        else:
            events = _request("chat/completions", payload, cancel_event, **affinity_kw)
        parts = []
        finished = False
        try:
            for event in events:
                if event.get("error"):
                    raise RuntimeError("Local LLM generation failed; check the inference server")
                if isinstance(event.get("usage"), dict):
                    last_usage = event["usage"]
                if isinstance(event.get("timings"), dict):
                    last_timings = event["timings"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or choice.get("message") or {}
                content = delta.get("content")
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                has_token_delta = (isinstance(content, str) and bool(content)) or (
                    isinstance(reasoning, str) and bool(reasoning)
                )
                if has_token_delta:
                    now_ts = time.monotonic()
                    if first_token_ts is None:
                        first_token_ts = now_ts
                    last_token_ts = now_ts
                if isinstance(content, str) and content:
                    parts.append(content)
                    if progress_callback:
                        progress_callback("progress", content)
                if choice.get("finish_reason"):
                    finished = True
            break
        except _LocalStreamOptionsUnsupported:
            if parts or not include_stream_options or (cancel_event and cancel_event.is_set()):
                raise
            include_stream_options = False
        except LocalContextLengthExceeded:
            if parts or (cancel_event and cancel_event.is_set()):
                raise
            shrunk = _drop_oldest_history_messages(attempt_messages)
            if shrunk is None:
                raise
            logging.warning(
                "Local LLM prompt exceeded context window; retrying after trimming history (%d -> %d messages)",
                len(attempt_messages),
                len(shrunk),
            )
            attempt_messages = shrunk
    if not finished or not parts:
        raise RuntimeError("Local LLM returned an incomplete or empty response")

    end_ts = time.monotonic()
    total_wall_s = max(0.0, end_ts - req_start_ts)
    in_tok, out_tok = extract_usage_token_counts(last_usage)
    if out_tok is None and isinstance(last_timings, dict):
        t_in, t_out = extract_usage_token_counts(last_timings)
        out_tok = t_out
        if in_tok is None:
            in_tok = t_in

    engine_tps = None
    decode_s = None
    if isinstance(last_timings, dict):
        engine_tps = last_timings.get("tokens_per_second")
        if engine_tps is None:
            engine_tps = last_timings.get("predicted_per_second")
        raw_decode_s = last_timings.get("decode_s")
        if isinstance(raw_decode_s, (int, float)) and not isinstance(raw_decode_s, bool) and raw_decode_s > 0:
            decode_s = float(raw_decode_s)
        else:
            pred_ms = last_timings.get("predicted_ms")
            if isinstance(pred_ms, (int, float)) and not isinstance(pred_ms, bool) and pred_ms > 0:
                decode_s = float(pred_ms) / 1000.0

    if engine_tps is None and decode_s is None and out_tok is not None:
        if (
            first_token_ts is not None
            and last_token_ts is not None
            and (last_token_ts - first_token_ts) >= 0.02
            and out_tok > 1
        ):
            engine_tps = (out_tok - 1) / (last_token_ts - first_token_ts)
        else:
            decode_s = total_wall_s

    metrics = build_response_metrics(
        output_tokens=out_tok,
        duration_s=decode_s,
        tok_per_sec=engine_tps,
        input_tokens=in_tok,
        total_duration_s=total_wall_s,
    )
    _last_local_metrics_var.set(metrics)
    if isinstance(metrics_out, dict) and metrics:
        metrics_out.update(metrics)
    return "".join(parts)
