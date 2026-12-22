"""Data normalization (spec 6.4): Unicode NFC, Thai Buddhist-era dates -> ISO-8601 UTC,
prices/currency, Thai land units (ไร่-งาน-ตร.ว.), control chars, PII masking.

Deterministic - no AI, zero token cost.

Date rule (spec): if the source has only a DATE with no time evidence, we do NOT
fabricate 00:00:00. The NormalizedDate carries iso_date + warnings, and
iso_datetime stays None until time evidence exists.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

from ..core.contracts import NormalizedDate
from ..core.security.masking import mask_pii

BUDA_OFFSET = 543
BANGKOK_TZ = ZoneInfo("Asia/Bangkok")
UTC = UTC

THAI_MONTHS = {
    "มกราคม": 1, "ม.ค.": 1, "ม.ค": 1, "january": 1, "jan": 1,
    "กุมภาพันธ์": 2, "ก.พ.": 2, "ก.พ": 2, "february": 2, "feb": 2,
    "มีนาคม": 3, "มี.ค.": 3, "มี.ค": 3, "march": 3, "mar": 3,
    "เมษายน": 4, "เม.ย.": 4, "เม.ย": 4, "april": 4, "apr": 4,
    "พฤษภาคม": 5, "พ.ค.": 5, "พ.ค": 5, "may": 5,
    "มิถุนายน": 6, "มิ.ย.": 6, "มิ.ย": 6, "june": 6, "jun": 6,
    "กรกฎาคม": 7, "ก.ค.": 7, "ก.ค": 7, "july": 7, "jul": 7,
    "สิงหาคม": 8, "ส.ค.": 8, "ส.ค": 8, "august": 8, "aug": 8,
    "กันยายน": 9, "ก.ย.": 9, "ก.ย": 9, "september": 9, "sep": 9, "sept": 9,
    "ตุลาคม": 10, "ต.ค.": 10, "ต.ค": 10, "october": 10, "oct": 10,
    "พฤศจิกายน": 11, "พ.ย.": 11, "พ.ย": 11, "november": 11, "nov": 11,
    "ธันวาคม": 12, "ธ.ค.": 12, "ธ.ค": 12, "december": 12, "dec": 12,
}

# --- text hygiene -------------------------------------------------------------

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str, *, mask_pi: bool = True) -> str:
    """Unicode NFC + strip control chars + tidy whitespace (+ optional PII mask)."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _CONTROL_RE.sub("", out)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse spaces/tabs; keep paragraph breaks (max 2 newlines).
    out = re.sub(r"[ \t\u00a0]+", " ", out)
    out = re.sub(r" ?\n ?", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = out.strip()
    if mask_pi:
        out = mask_pii(out)
    return out


# --- dates ----------------------------------------------------------------------

_TZ_ABBR = {
    "GMT": 0, "UTC": 0, "Z": 0,
    "ICT": 7 * 3600, "+07": 7 * 3600,
    "JST": 9 * 3600, "SGT": 8 * 3600,
}


def _buddhist_to_ce(year: int) -> tuple[int, bool]:
    """Year > 2400 is Buddhist Era -> convert to CE (-543)."""
    if year > 2400:
        return year - BUDA_OFFSET, True
    return year, False


_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([+\-]\d{2}:?\d{2}|Z|[A-Z]{2,5})?", re.IGNORECASE)
_ISO_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?\s*([+\-]\d{2}:?\d{2}|Z)?")
_THAI_DATE_RE = re.compile(r"(\d{1,2})\s*([ก-๛A-Za-z.]+)\s*(\d{4})(?:\s*,?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?)?")
_DMY_RE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?")


def parse_date(raw: str | None, *, assume_thai_tz: bool = True) -> NormalizedDate:
    """Parse a date string in any supported format into a NormalizedDate.

    Returns warnings for every assumption made. Never fabricates a time when
    the source only carries a date.
    """
    warnings: list[str] = []
    if not raw or not raw.strip():
        return NormalizedDate(warnings=["no_date_provided"])
    original = raw.strip()
    text = clean_text(original, mask_pi=False)

    # 1. ISO-8601 with optional time.
    m = _ISO_RE.search(text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        year_ce, was_buddhist = _buddhist_to_ce(year)
        if was_buddhist:
            warnings.append("buddhist_era_converted")
        hour = int(m.group(4)) if m.group(4) else None
        minute = int(m.group(5)) if m.group(5) else 0
        second = int(m.group(6)) if m.group(6) else 0
        tz_info = _resolve_tz(m.group(7), warnings, assume_thai_tz, has_time=hour is not None)
        return _build(year_ce, month, day, hour, minute, second, tz_info, original, warnings)

    # 2. RFC-822 (RSS pubDate): "Fri, 09 Aug 2024 10:00:00 GMT".
    try:
        dt = parsedate_to_datetime(text)
        if dt is not None:
            year_ce, was_buddhist = _buddhist_to_ce(dt.year)
            if was_buddhist:
                warnings.append("buddhist_era_converted")
            dt = dt.replace(year=year_ce)
            dt_utc = dt.astimezone(UTC)
            return NormalizedDate(
                iso_date=dt_utc.strftime("%Y-%m-%d"),
                iso_datetime=dt_utc.isoformat(),
                original=original,
                timezone_assumption=dt.tzname() or "UTC",
                warnings=warnings,
            )
    except (TypeError, ValueError, OverflowError):
        pass

    # 3. Thai: "9 สิงหาคม 2567" / "9 ส.ค. 2567 14:30".
    m = _THAI_DATE_RE.search(text)
    if m:
        day = int(m.group(1))
        month_name = m.group(2).lower().rstrip(".")
        month = _lookup_month(month_name, warnings)
        year = int(m.group(3))
        year_ce, was_buddhist = _buddhist_to_ce(year)
        if was_buddhist:
            warnings.append("buddhist_era_converted")
        hour = int(m.group(4)) if m.group(4) else None
        minute = int(m.group(5)) if m.group(5) else 0
        second = int(m.group(6)) if m.group(6) else 0
        tz_info = _resolve_tz(None, warnings, assume_thai_tz, has_time=hour is not None)
        if month is None:
            return NormalizedDate(original=original, warnings=warnings + ["unparseable_month"])
        return _build(year_ce, month, day, hour, minute, second, tz_info, original, warnings)

    # 4. D/M/Y (Thai convention: day first).
    m = _DMY_RE.search(text)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        year_ce, was_buddhist = _buddhist_to_ce(year)
        if was_buddhist:
            warnings.append("buddhist_era_converted")
        hour = int(m.group(4)) if m.group(4) else None
        minute = int(m.group(5)) if m.group(5) else 0
        second = int(m.group(6)) if m.group(6) else 0
        tz_info = _resolve_tz(None, warnings, assume_thai_tz, has_time=hour is not None)
        return _build(year_ce, month, day, hour, minute, second, tz_info, original, warnings)

    warnings.append("unparseable_date")
    return NormalizedDate(original=original, warnings=warnings)


def _lookup_month(name: str, warnings: list[str]) -> int | None:
    month = THAI_MONTHS.get(name)
    if month is None:
        warnings.append("unknown_month_name")
    return month


def _resolve_tz(token: str | None, warnings: list[str], assume_thai: bool, has_time: bool) -> timezone:
    if token:
        token = token.upper()
        if token == "Z" or token in ("UTC", "GMT"):
            return UTC
        m = re.match(r"^([+-])(\d{2}):?(\d{2})$", token)
        if m:
            sign = 1 if m.group(1) == "+" else -1
            return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))
        if token in _TZ_ABBR:
            warnings.append(f"tz_abbr_assumed:{token}")
            return timezone(timedelta(seconds=_TZ_ABBR[token]))
    if has_time and assume_thai:
        warnings.append("timezone_assumed_asia_bangkok")
        return BANGKOK_TZ
    return UTC


def _build(year: int, month: int, day: int, hour: int | None, minute: int, second: int,
           tz: timezone, original: str, warnings: list[str]) -> NormalizedDate:
    iso_date = f"{year:04d}-{month:02d}-{day:02d}"
    if hour is None:
        # Date-only source: do NOT fabricate 00:00:00 (spec 6.4).
        warnings.append("date_only_no_time_evidence")
        return NormalizedDate(
            iso_date=iso_date, iso_datetime=None, original=original,
            timezone_assumption=None, warnings=warnings,
        )
    try:
        dt = datetime(year, month, day, hour, minute, second, tzinfo=tz)
    except ValueError:
        warnings.append("invalid_calendar_date")
        return NormalizedDate(iso_date=iso_date, original=original, warnings=warnings)
    dt_utc = dt.astimezone(UTC)
    return NormalizedDate(
        iso_date=dt_utc.strftime("%Y-%m-%d"),
        iso_datetime=dt_utc.isoformat(),
        original=original,
        timezone_assumption=str(dt.tzinfo),
        warnings=warnings,
    )


# --- prices & currency -----------------------------------------------------------

_CURRENCY_MAP = {
    "฿": "THB", "บาท": "THB", "thb": "THB",
    "$": "USD", "usd": "USD", "dollar": "USD",
    "€": "EUR", "eur": "EUR",
    "¥": "JPY", "jen": "JPY", "jpy": "JPY", "円": "JPY",
    "£": "GBP", "gbp": "GBP",
}

_MULTIPLIERS = {"ล้าน": 1_000_000, "พัน": 1_000, "หมื่น": 10_000, "แสน": 100_000}

_PRICE_RE = re.compile(
    r"(฿|\$|€|¥|£)?\s*([\d][\d,\s]*(?:\.\d+)?)\s*(ล้าน|พัน|หมื่น|แสน)?\s*(บาท|THB|USD|EUR|JPY|GBP|baht)?",
    re.IGNORECASE,
)


def parse_price(raw: str | None) -> tuple[float | None, str | None]:
    """Conservative price+currency extraction. Returns (price, currency) or (None, None)."""
    if not raw:
        return None, None
    text = clean_text(raw, mask_pi=False)
    m = _PRICE_RE.search(text)
    if not m:
        return None, None
    symbol, number_str, multiplier, currency_word = m.groups()
    try:
        number = float(number_str.replace(",", "").replace(" ", ""))
    except ValueError:
        return None, None
    if multiplier:
        number *= _MULTIPLIERS[multiplier]
    currency = None
    lookup = {k.lower(): v for k, v in _CURRENCY_MAP.items()}
    lookup["baht"] = "THB"
    for token in (symbol, currency_word):
        if token and token.lower() in lookup:
            currency = lookup[token.lower()]
            break
    return number, currency


# --- Thai land units ----------------------------------------------------------------

_LAND_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ไร่|งาน|ตร\.?ว\.?|ตร\.?วา|sq\.?\s*wah?)", re.IGNORECASE)
_SQUARED_WA = 4.0  # 1 ตร.ว. = 4 m^2; 1 งาน = 400 ตร.ว.; 1 ไร่ = 1600 ตร.ว. = 1600 m^2


def parse_land_area(raw: str | None) -> float | None:
    """Convert '5 ไร่ 2 งาน 30 ตร.ว.' to square meters (standard numeric type)."""
    if not raw:
        return None
    text = clean_text(raw, mask_pi=False).lower()
    total = 0.0
    found = False
    for m in _LAND_RE.finditer(text):
        value = float(m.group(1))
        unit = m.group(2)
        found = True
        if unit in ("ไร่",):
            total += value * 1600.0
        elif unit == "งาน":
            total += value * 400.0
        else:
            total += value * _SQUARED_WA
    return total if found else None
