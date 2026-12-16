"""Expense totals from CSV-like lines."""


def load_rows(lines):
    """Parse lines of ``category,amount`` with a header line first; blank lines are ignored."""
    rows = []
    header = [name.strip() for name in lines[0].strip().split(",")]
    for line in lines[1:]:
        if not line.strip():
            continue
        values = line.rstrip("\n").split(",")
        rows.append(dict(zip(header, values)))
    return rows


def _amount(row):
    """The row's amount as a float, or None when it is empty. The legacy exporter names the column ``value``."""
    raw = row.get("amount", row.get("value"))
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


def _valued_rows(rows):
    for row in rows:
        amount = _amount(row)
        if amount is not None:
            yield row["category"], amount


def totals_by_category(rows):
    """Sum of the amounts per category."""
    out = {}
    for category, amount in _valued_rows(rows):
        out[category] = out.get(category, 0.0) + amount
    return out


def average_by_category(rows):
    """Mean amount per category."""
    sums = totals_by_category(rows)
    counts = {}
    for category, _ in _valued_rows(rows):
        counts[category] = counts.get(category, 0) + 1
    return {category: sums[category] / counts[category] for category in sums}
