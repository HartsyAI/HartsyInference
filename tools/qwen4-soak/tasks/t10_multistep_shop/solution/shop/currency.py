"""Price parsing without floats."""
import re

_PRICE = re.compile(r"^\$?(\d+)(?:\.(\d{1,2}))?$")


def to_cents(text):
    """``"12.5"`` -> 1250, ``"$3"`` -> 300; ValueError for anything that is not such a price."""
    match = _PRICE.match(text.strip())
    if not match:
        raise ValueError(f"not a price: {text!r}")
    whole, frac = match.group(1), (match.group(2) or "").ljust(2, "0")
    return int(whole) * 100 + int(frac)
