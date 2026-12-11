"""Recognise provider usage-limit messages and extract reset times from them.

Consumer surfaces report limits in prose ("You've reached your limit. Try
again after 3:00 PM", "Claude AI usage limit reached|1749924000",
"Quota exceeded ... RESOURCE_EXHAUSTED"). We turn those into
``QuotaExhaustedError``/``RateLimitedError`` with the best reset time we can find.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from sub_agent_os.core.errors import ProviderError, QuotaExhaustedError, RateLimitedError

_QUOTA = re.compile(
    r"usage limit|limit reached|reached (?:the|your) (?:\w+ )?limit|quota (?:exceeded|exhausted)"
    r"|exceeded your (?:current )?quota|resource[_ ]exhausted|out of (?:credits|quota)"
    r"|message (?:limit|cap)|limit (?:resets|will reset)",
    re.I,
)
_THROTTLE = re.compile(r"rate[- ]limit(?:ed)?|too many requests|\b429\b|slow down|overloaded", re.I)
_EPOCH = re.compile(r"(?<!\d)(1[6-9]\d{8})(?!\d)")
_RELATIVE = re.compile(
    r"\bin\s+(?:about\s+)?(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b", re.I
)
_CLOCK = re.compile(
    r"\b(?:after|at|until|resets?(?:\s+at)?)\s+(\d{1,2})(?::(\d{2}))?\s*([ap])?\.?\s*m?\.?\b", re.I
)


def looks_like_quota_message(text: str) -> bool:
    return bool(_QUOTA.search(text))


def looks_like_throttle_message(text: str) -> bool:
    return bool(_THROTTLE.search(text))


def parse_reset_hint(text: str, *, now: float) -> float | None:
    """Best-effort UNIX timestamp at which a limit message says capacity returns."""
    if match := _EPOCH.search(text):
        return float(match.group(1))
    if match := _RELATIVE.search(text):
        amount = float(match.group(1))
        unit = match.group(2).lower()
        factor = 3600.0 if unit.startswith("h") else 60.0 if unit.startswith("m") else 1.0
        return now + amount * factor
    if match := _CLOCK.search(text):
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = (match.group(3) or "").lower()
        if hour > 23 or minute > 59 or (meridiem and not 1 <= hour <= 12):
            return None
        if meridiem == "p" and hour != 12:
            hour += 12
        elif meridiem == "a" and hour == 12:
            hour = 0
        local_now = datetime.fromtimestamp(now).astimezone()
        candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= local_now:
            candidate += timedelta(days=1)
        return candidate.timestamp()
    return None


def limit_error(text: str, *, provider: str, now: float) -> ProviderError | None:
    """Classify a limit message, or return ``None`` if the text is not one."""
    if looks_like_quota_message(text):
        return QuotaExhaustedError(text.strip()[:500], provider=provider, reset_at=parse_reset_hint(text, now=now))
    if looks_like_throttle_message(text):
        reset = parse_reset_hint(text, now=now)
        retry_after = max(0.0, reset - now) if reset is not None else None
        return RateLimitedError(text.strip()[:500], provider=provider, retry_after=retry_after)
    return None
