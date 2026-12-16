"""A shopping cart."""
from shop.helpers import fmt_price


class Cart:
    def __init__(self):
        self.lines = []

    def add(self, name, price_text, qty=1):
        """Add ``qty`` of ``name`` at ``price_text`` (e.g. "12.50") each."""
        cents = int(float(price_text.strip().lstrip("$")) * 100)
        self.lines.append((name, cents, qty))

    def total_cents(self):
        return sum(cents * qty for _, cents, qty in self.lines)

    def summary(self):
        return f"{len(self.lines)} lines, total {fmt_price(self.total_cents())}"
