"""A set of integers stored as intervals."""
import bisect


def _check(start, end):
    for value in (start, end):
        if type(value) is not int:
            raise TypeError(f"interval bounds must be int, got {type(value).__name__}")


class IntervalSet:
    """A set of integers kept as sorted, disjoint, non-adjacent half-open intervals ``[start, end)``."""

    def __init__(self):
        self._spans = []

    def add(self, start, end):
        _check(start, end)
        if start >= end:
            return
        kept = []
        for a, b in self._spans:
            if b < start or a > end:
                kept.append((a, b))
            else:
                start, end = min(a, start), max(b, end)
        kept.append((start, end))
        self._spans = sorted(kept)

    def remove(self, start, end):
        _check(start, end)
        if start >= end:
            return
        kept = []
        for a, b in self._spans:
            if b <= start or a >= end:
                kept.append((a, b))
                continue
            if a < start:
                kept.append((a, start))
            if b > end:
                kept.append((end, b))
        self._spans = kept

    def __contains__(self, x):
        at = bisect.bisect_right(self._spans, (x, float("inf"))) - 1
        return at >= 0 and self._spans[at][0] <= x < self._spans[at][1]

    def __iter__(self):
        return iter(list(self._spans))

    def __len__(self):
        return len(self._spans)

    def total(self):
        return sum(b - a for a, b in self._spans)
