"""Real token-per-second (tok/s) response metrics helpers for KookAI.

Only provider-reported token counts produce metrics. Responses without a real
positive output token count return ``None`` so Web and Mobile clients hide the
speed badge instead of showing heuristic character/word estimates.
"""

from __future__ import annotations

import math
from typing import Any, Optional

MAX_REASONABLE_TOK_PER_SEC = 100_000.0
MIN_MEASURED_DURATION_SECONDS = 0.005


def _positive_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value > 0 and value.is_integer():
            return int(value)
        return None
    return None


def _non_negative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0 and value.is_integer():
            return int(value)
        return None
    return None


def _positive_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num


def extract_usage_token_counts(usage: Any) -> tuple[Optional[int], Optional[int]]:
    """Extract ``(input_tokens, output_tokens)`` from a provider usage mapping."""
    if not isinstance(usage, dict):
        return (None, None)

    out_tok = None
    for key in ("output_tokens", "completion_tokens", "outputTokens", "output", "predicted_n"):
        candidate = _positive_int(usage.get(key))
        if candidate is not None:
            out_tok = candidate
            break

    in_tok = None
    for key in ("input_tokens", "prompt_tokens", "inputTokens", "input", "prompt_n"):
        candidate = _non_negative_int(usage.get(key))
        if candidate is not None:
            in_tok = candidate
            break

    return (in_tok, out_tok)


def build_response_metrics(
    *,
    output_tokens: Any,
    duration_s: Any = None,
    tok_per_sec: Any = None,
    input_tokens: Any = None,
    total_duration_s: Any = None,
) -> Optional[dict[str, Any]]:
    """Build a normalized metrics payload when real output tokens and timing exist."""
    out_tok = _positive_int(output_tokens)
    if out_tok is None:
        return None

    explicit_tps = _positive_float(tok_per_sec)
    gen_dur_s = _positive_float(duration_s)
    wall_dur_s = _positive_float(total_duration_s)

    if explicit_tps is not None:
        raw_tps = explicit_tps
    elif gen_dur_s is not None and gen_dur_s >= MIN_MEASURED_DURATION_SECONDS:
        raw_tps = out_tok / gen_dur_s
    elif wall_dur_s is not None and wall_dur_s >= MIN_MEASURED_DURATION_SECONDS:
        raw_tps = out_tok / wall_dur_s
    else:
        return None

    if not math.isfinite(raw_tps) or raw_tps <= 0 or raw_tps > MAX_REASONABLE_TOK_PER_SEC:
        return None

    rounded_tps = round(raw_tps, 1)
    if rounded_tps <= 0:
        rounded_tps = round(raw_tps, 2)
    if rounded_tps <= 0:
        return None

    effective_dur_s = (
        wall_dur_s
        if wall_dur_s is not None
        else (gen_dur_s if gen_dur_s is not None else (out_tok / raw_tps))
    )
    duration_ms = max(1, int(round(effective_dur_s * 1000.0)))

    metrics: dict[str, Any] = {
        "tok_per_sec": rounded_tps,
        "output_tokens": out_tok,
        "duration_ms": duration_ms,
    }
    in_tok = _non_negative_int(input_tokens)
    if in_tok is not None:
        metrics["input_tokens"] = in_tok
    return metrics


def normalize_response_metrics(raw: Any) -> Optional[dict[str, Any]]:
    """Validate and normalize a stored or incoming response metrics dictionary."""
    if not isinstance(raw, dict):
        return None
    # Reject estimated/synthetic payloads if any external caller ever passes one.
    if raw.get("is_estimated") is True or raw.get("estimated") is True:
        return None

    out_tok = _positive_int(raw.get("output_tokens"))
    tps = _positive_float(raw.get("tok_per_sec"))
    if out_tok is None or tps is None or tps > MAX_REASONABLE_TOK_PER_SEC:
        return None

    rounded_tps = round(tps, 1)
    if rounded_tps <= 0:
        rounded_tps = round(tps, 2)
    if rounded_tps <= 0:
        return None

    dur_ms = _positive_int(raw.get("duration_ms"))
    metrics: dict[str, Any] = {
        "tok_per_sec": rounded_tps,
        "output_tokens": out_tok,
    }
    if dur_ms is not None:
        metrics["duration_ms"] = dur_ms
    in_tok = _non_negative_int(raw.get("input_tokens"))
    if in_tok is not None:
        metrics["input_tokens"] = in_tok
    return metrics
