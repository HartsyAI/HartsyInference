"""Daily sales report."""
from shop.helpers import format_price as money


def daily_report(sales):
    """``sales`` maps a day to a list of integer cent amounts (refunds are negative)."""
    out = []
    for day in sorted(sales):
        out.append(f"{day}: {money(sum(sales[day]))}")
    return out
