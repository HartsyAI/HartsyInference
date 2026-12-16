"""A set of integers stored as intervals."""


class IntervalSet:
    """A set of integers kept as sorted, disjoint, half-open intervals ``[start, end)``.

    - ``add(start, end)`` adds every integer in ``[start, end)``. Overlapping intervals are merged, and so are
      adjacent ones: adding ``[1, 3)`` and ``[3, 5)`` stores the single interval ``[1, 5)``.
    - ``remove(start, end)`` removes every integer in ``[start, end)``; removing the middle of an interval splits it
      in two.
    - For both, a range with ``start >= end`` is empty and changes nothing.
    - ``start`` and ``end`` must be ``int`` (``bool`` is not accepted); anything else raises TypeError.
    - ``x in s`` is True when the integer ``x`` is in the set.
    - Iterating yields the intervals as ``(start, end)`` tuples in ascending order.
    - ``len(s)`` is the number of stored intervals; ``s.total()`` is the number of integers in the set.
    """

    def __init__(self):
        raise NotImplementedError

    def add(self, start, end):
        raise NotImplementedError

    def remove(self, start, end):
        raise NotImplementedError

    def __contains__(self, x):
        raise NotImplementedError

    def __iter__(self):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def total(self):
        raise NotImplementedError
