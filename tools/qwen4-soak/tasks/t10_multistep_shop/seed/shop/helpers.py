"""Shared helpers."""


def fmt_price(cents):
    """Format integer cents as dollars: 1234 -> "$12.34"."""
    return f"${cents // 100}.{cents % 100:02d}"
