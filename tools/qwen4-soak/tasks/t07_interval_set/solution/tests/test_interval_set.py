import unittest

from intervals.interval_set import IntervalSet


class IntervalSetTests(unittest.TestCase):
    def test_add_merges_adjacent(self):
        s = IntervalSet()
        s.add(1, 3)
        s.add(3, 5)
        self.assertEqual(list(s), [(1, 5)])

    def test_remove_splits(self):
        s = IntervalSet()
        s.add(0, 10)
        s.remove(3, 5)
        self.assertEqual(list(s), [(0, 3), (5, 10)])
        self.assertEqual(s.total(), 8)


if __name__ == "__main__":
    unittest.main()
