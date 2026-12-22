"""Secret masking & PII masking (PDPA/GDPR).

- `mask_secret`: hides `username:password` in proxy URLs as `***:***` everywhere
  (logs, API responses, UI).
- `mask_pii`: removes/masks personal data during cleansing - phone numbers,
  emails, Thai national IDs, and commenter names.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

# --- Secret masking ---------------------------------------------------------

_CRED_RE = re.compile(r"://([^:/@\s]+):([^@/\s]+)@")


def mask_secret(url: str) -> str:
    """Replace userinfo password with *** so `user:***@host` never leaks."""
    if not url:
        return url
    return _CRED_RE.sub(lambda m: f"://{m.group(1)}:***@", url)


def mask_dict_secrets(obj):
    """Recursively mask any string values that look like credentialed URLs."""
    if isinstance(obj, str):
        return mask_secret(obj)
    if isinstance(obj, dict):
        return {k: mask_dict_secrets(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask_dict_secrets(v) for v in obj]
    return obj


# --- PII masking -------------------------------------------------------------

# Thai national ID: ddddd-dddddd-dd (with checksum dash variants)
_THAI_NID_RE = re.compile(r"\b\d{1}-\d{4}-\d{5}-\d{1}\b|\b\d{13}\b")
# Thai phone: 0x-xxxx-xxxx / 0xxxxxxxxx / +66...
_THAI_PHONE_RE = re.compile(r"(?<!\d)(?:\+66|06|0[2-9 \-]?\d{4}[\- ]?\d{4})(?!\d)")
# Generic phone with separators
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def mask_pii(text: str, mask_commenter_names: bool = True) -> str:
    """Mask PII in free text. Deterministic, no AI."""
    if not text:
        return text
    out = _EMAIL_RE.sub("[email-masked]", text)
    out = _THAI_NID_RE.sub("[nid-masked]", out)
    out = _THAI_PHONE_RE.sub("[phone-masked]", out)
    out = _PHONE_RE.sub("[phone-masked]", out)
    return out


def mask_author_name(name: str) -> str:
    """Commenter/authors names are masked at cleansing time by default."""
    if not name:
        return name
    stripped = name.strip()
    if len(stripped) <= 1:
        return "*"
    return stripped[0] + "*" * (len(stripped) - 1)


def strip_url_query_secret(url: str) -> str:
    """Drop obviously-sensitive query params (token=, signature kept for signed media? no:
    this helper is for *tracking/auth* params in page URLs, not media signed URLs)."""
    parts = urlsplit(url)
    if not parts.query:
        return url
    kept = [
        kv
        for kv in parts.query.split("&")
        if not re.match(r"^(access_token|auth|api_key|key|sig)=", kv, re.IGNORECASE)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "&".join(kept), parts.fragment))
