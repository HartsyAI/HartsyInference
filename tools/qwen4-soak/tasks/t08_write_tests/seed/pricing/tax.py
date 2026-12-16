"""Sales tax."""
from decimal import ROUND_HALF_UP, Decimal

RATES = {"north": 0.20, "south": 0.15, "islands": 0.05}


def round_money(value):
    """Round to 2 decimals, halves away from zero on the decimal value (0.125 -> 0.13, 2.675 -> 2.68)."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def compute_tax(amount, region, exempt=False):
    """Tax due on ``amount`` in ``region``.

    - ``amount`` below 0 raises ValueError (even when exempt).
    - An unknown region raises KeyError (even when exempt).
    - ``exempt=True`` gives 0.0.
    - Amounts of 1000 or more pay the region's rate plus 0.02 (2 percentage points).
    - The result is rounded with ``round_money``.
    """
    if amount < 0:
        raise ValueError("negative amount")
    rate = RATES[region]
    if exempt:
        return 0.0
    if amount >= 1000:
        rate += 0.02
    return round_money(amount * rate)
