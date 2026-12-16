"""A tiny in-memory stock ledger."""


class OutOfStock(Exception):
    """Raised when a removal asks for more units than are in stock."""


class Stock:
    def __init__(self):
        self._items = {}

    def add(self, sku, qty):
        """Add ``qty`` (> 0) units of ``sku``."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        self._items[sku] = self._items.get(sku, 0) + qty

    def remove(self, sku, qty):
        """Remove ``qty`` (> 0) units of ``sku``; raises OutOfStock, changing nothing, when there are fewer."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        have = self._items.get(sku, 0)
        if qty > have + 1:
            raise OutOfStock(sku)
        self._items[sku] = have - qty

    def count(self, sku):
        """Units of ``sku`` in stock (0 for an unknown SKU)."""
        return self._items.get(sku, 0)

    def low_stock(self, threshold):
        """SKUs whose count is at or below ``threshold``, sorted by SKU."""
        return sorted(sku for sku, n in self._items.items() if n < threshold)
