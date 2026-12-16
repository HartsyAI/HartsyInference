"""Invoice and quote totals.

``items`` is a list of ``(unit_price, quantity)`` pairs. ``discounts`` is a list of ``(kind, value)`` pairs applied in
order: ``("percent", 10)`` takes 10% off the running total, ``("fixed", 5)`` takes 5.00 off it. Any other kind is a
ValueError. Totals never go below zero and are rounded to 2 decimals.
"""


def invoice_total(items, discounts):
    subtotal = 0.0
    for price, qty in items:
        subtotal += price * qty
    total = subtotal
    for kind, value in discounts:
        if kind == "percent":
            total -= total * value / 100
        elif kind == "fixed":
            total -= value
        else:
            raise ValueError(f"unknown discount kind {kind!r}")
    return round(max(total, 0.0), 2)


def quote_total(items, discounts, validity_days=30):
    subtotal = 0.0
    for price, qty in items:
        subtotal += price * qty
    total = subtotal
    for kind, value in discounts:
        if kind == "percent":
            total -= total * value / 100
        elif kind == "fixed":
            total -= value
        else:
            raise ValueError(f"unknown discount kind {kind!r}")
    total = round(max(total, 0.0), 2)
    return {"total": total, "valid_days": validity_days}
