"""Receipt rendering."""
from shop import helpers


def render(cart):
    lines = [f"{name} x{qty} @ {helpers.format_price(cents)}" for name, cents, qty in cart.lines]
    lines.append(f"TOTAL {helpers.format_price(cart.total_cents())}")
    return "\n".join(lines)
