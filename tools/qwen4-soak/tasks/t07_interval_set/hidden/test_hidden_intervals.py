import random
import unittest

from intervals.interval_set import IntervalSet


def make(*ranges):
    s = IntervalSet()
    for start, end in ranges:
        s.add(start, end)
    return s


class HiddenIntervalSetTests(unittest.TestCase):
    def test_empty(self):
        s = IntervalSet()
        self.assertEqual(list(s), [])
        self.assertEqual(len(s), 0)
        self.assertEqual(s.total(), 0)
        self.assertNotIn(0, s)

    def test_merge_overlap_and_adjacent(self):
        self.assertEqual(list(make((1, 3), (3, 5))), [(1, 5)])
        self.assertEqual(list(make((1, 4), (2, 6))), [(1, 6)])
        self.assertEqual(list(make((10, 12), (1, 3), (5, 7))), [(1, 3), (5, 7), (10, 12)])
        self.assertEqual(list(make((10, 12), (1, 3), (5, 7), (2, 11))), [(1, 12)])
        self.assertEqual(list(make((1, 3), (4, 6))), [(1, 3), (4, 6)])

    def test_empty_ranges_are_noops(self):
        s = make((1, 3))
        s.add(5, 5)
        s.add(7, 6)
        s.remove(2, 2)
        s.remove(3, 1)
        self.assertEqual(list(s), [(1, 3)])

    def test_remove_splits_and_trims(self):
        s = make((0, 10))
        s.remove(3, 5)
        self.assertEqual(list(s), [(0, 3), (5, 10)])
        s.remove(0, 1)
        s.remove(9, 20)
        self.assertEqual(list(s), [(1, 3), (5, 9)])
        s.remove(2, 6)
        self.assertEqual(list(s), [(1, 2), (6, 9)])
        s.remove(-100, 100)
        self.assertEqual(list(s), [])

    def test_contains_boundaries(self):
        s = make((1, 3), (5, 6))
        self.assertIn(1, s)
        self.assertIn(2, s)
        self.assertNotIn(3, s)
        self.assertNotIn(0, s)
        self.assertIn(5, s)
        self.assertNotIn(6, s)

    def test_len_and_total(self):
        s = make((1, 3), (5, 9))
        self.assertEqual(len(s), 2)
        self.assertEqual(s.total(), 6)

    def test_type_checks(self):
        s = IntervalSet()
        for bad in [(1.0, 2), (1, "2"), (None, 3), (True, 4)]:
            with self.assertRaises(TypeError):
                s.add(*bad)
            with self.assertRaises(TypeError):
                s.remove(*bad)

    def test_against_python_set(self):
        rng = random.Random(6024)
        s, ref = IntervalSet(), set()
        for _ in range(600):
            start = rng.randint(-30, 30)
            end = start + rng.randint(-3, 12)
            if rng.random() < 0.6:
                s.add(start, end)
                ref.update(range(start, end))
            else:
                s.remove(start, end)
                ref.difference_update(range(start, end))
            intervals = list(s)
            for (a1, b1), (a2, b2) in zip(intervals, intervals[1:]):
                self.assertLess(b1, a2, intervals)
            self.assertTrue(all(a < b for a, b in intervals), intervals)
            self.assertEqual({x for a, b in intervals for x in range(a, b)}, ref)
            self.assertEqual(s.total(), len(ref))
        for x in range(-40, 50):
            self.assertEqual(x in s, x in ref)


if __name__ == "__main__":
    unittest.main()
