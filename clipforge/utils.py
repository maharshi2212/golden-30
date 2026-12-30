"""Small formatting and general-purpose helpers."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timezone


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string with a Z suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def clock(seconds: float) -> str:
    """Format seconds as m:ss (or h:mm:ss for long videos), rounding down."""
    seconds = max(0.0, float(seconds or 0.0))
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def round_to(value: float, step: float = 0.1) -> float:
    return round(round(value / step) * step, 3)


def truncate_text(text: str, limit: int) -> str:
    """Collapse whitespace and cut to at most limit characters at a word boundary."""
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 1)]
    if " " in cut and not cut.endswith(" "):
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,.;:!?-") + "…"


def slugify(text: str, max_length: int = 64) -> str:
    """Turn a title into a safe ASCII filename stem."""
    normalized = unicodedata.normalize("NFKD", text or "")
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    ascii_text = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    if len(ascii_text) > max_length:
        ascii_text = ascii_text[:max_length].rsplit("-", 1)[0].strip("-")
    return ascii_text or "golden-30-clip"


def words(text: str) -> list[str]:
    """A language-tolerant word splitter (handles apostrophes and unicode letters)."""
    return re.findall(r"[\w’']+", text or "", flags=re.UNICODE)


def human_duration(seconds: float) -> str:
    """E.g. '1 hr 15 min' or '4 min 12 sec' for friendly error messages."""
    seconds = max(0, int(round(seconds)))
    minutes, _ = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours and minutes:
        return f"{hours} hr {minutes} min"
    if hours:
        return f"{hours} hr"
    if minutes:
        return f"{minutes} min"
    return f"{seconds} sec"


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
