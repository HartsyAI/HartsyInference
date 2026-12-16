"""A shopping cart."""
from shop.currency import to_cents
from shop.helpers import format_price


class Cart:
    def __init__(self):
        self.lines = []

    def add(self, name, price_text, qty=1):
        """Add ``qty`` of ``name`` at ``price_text`` (e.g. "12.50") each."""
        self.lines.append((name, to_cents(price_text), qty))

    def total_cents(self):
        return sum(cents * qty for _, cents, qty in self.lines)

    def summary(self):
        return f"{len(self.lines)} lines, total {format_price(self.total_cents())}"
