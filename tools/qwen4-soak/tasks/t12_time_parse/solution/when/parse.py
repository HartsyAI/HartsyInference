"""Timestamp parsing for the scheduler."""
import re
from datetime import datetime, timedelta, timezone

_ABSOLUTE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(Z|[+-]\d{2}:?\d{2})?)?$")
_RELATIVE = re.compile(r"^now((?:[+-]\d+[smhd])*)$")
_TERM = re.compile(r"([+-])(\d+)([smhd])")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


def _offset(text):
    if text is None or text == "Z":
        return timedelta(0)
    sign = -1 if text[0] == "-" else 1
    digits = text[1:].replace(":", "")
    if len(digits) != 4:
        raise ValueError(f"bad offset {text!r}")
    hours, minutes = int(digits[:2]), int(digits[2:])
    if hours >= 24 or minutes >= 60:
        raise ValueError(f"bad offset {text!r}")
    return sign * timedelta(hours=hours, minutes=minutes)


def parse_when(text: str, now: datetime) -> datetime:
    """Parse ``text`` into an aware datetime in UTC (see the task for the accepted forms)."""
    text = text.strip()
    if text.startswith("@"):
        if not re.fullmatch(r"\d+", text[1:]):
            raise ValueError(f"bad epoch {text!r}")
        return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=int(text[1:]))
    relative = _RELATIVE.match(text)
    if relative:
        result = now
        for sign, amount, unit in _TERM.findall(relative.group(1)):
            delta = timedelta(**{_UNITS[unit]: int(amount)})
            result = result + delta if sign == "+" else result - delta
        return result.astimezone(timezone.utc)
    match = _ABSOLUTE.match(text)
    if not match:
        raise ValueError(f"unrecognised time {text!r}")
    year, month, day, hour, minute, second, offset = match.groups()
    try:
        local = datetime(int(year), int(month), int(day), int(hour or 0), int(minute or 0), int(second or 0))
    except ValueError as error:
        raise ValueError(f"impossible time {text!r}: {error}") from None
    return (local - _offset(offset)).replace(tzinfo=timezone.utc)
