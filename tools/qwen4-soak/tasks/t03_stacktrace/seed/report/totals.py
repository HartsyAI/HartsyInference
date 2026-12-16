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


def totals_by_category(rows):
    """Sum of the amounts per category."""
    out = {}
    for row in rows:
        out[row["category"]] = out.get(row["category"], 0.0) + float(row["amount"])
    return out


def average_by_category(rows):
    """Mean amount per category."""
    sums = totals_by_category(rows)
    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    return {category: sums[category] / counts[category] for category in sums}
