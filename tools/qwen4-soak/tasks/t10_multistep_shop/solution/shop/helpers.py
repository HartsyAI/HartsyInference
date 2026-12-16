"""Shared helpers."""


def format_price(cents):
    """Format integer cents as dollars: 1234 -> "$12.34", -150 -> "-$1.50"."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100}.{cents % 100:02d}"
