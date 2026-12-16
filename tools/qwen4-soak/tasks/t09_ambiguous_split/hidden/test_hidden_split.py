import os
import re
import unittest

from money.split import split_bill

HERE = os.path.dirname(os.path.abspath(__file__))


def decision():
    path = os.path.join(HERE, "..", "DECISIONS.md")
    with open(path, encoding="utf-8") as handle:
        found = re.findall(r"^\s*leftover:\s*(first|last)\s*$", handle.read(), re.IGNORECASE | re.MULTILINE)
    if len(set(f.lower() for f in found)) != 1:
        raise AssertionError(f"DECISIONS.md must hold exactly one 'leftover: first|last' choice, found {found}")
    return found[0].lower()


class HiddenSplitTests(unittest.TestCase):
    def test_decision_recorded_with_a_reason(self):
        decision()
        with open(os.path.join(HERE, "..", "DECISIONS.md"), encoding="utf-8") as handle:
            text = handle.read()
        self.assertGreater(len(re.sub(r"leftover:\s*\w+", "", text).strip()), 15, "the decision needs a reason")

    def test_follows_the_decision(self):
        if decision() == "first":
            self.assertEqual(split_bill(100, 3), [34, 33, 33])
            self.assertEqual(split_bill(5, 3), [2, 2, 1])
        else:
            self.assertEqual(split_bill(100, 3), [33, 33, 34])
            self.assertEqual(split_bill(5, 3), [1, 2, 2])

    def test_invariants(self):
        for total in range(0, 120, 7):
            for people in range(1, 9):
                shares = split_bill(total, people)
                self.assertEqual(len(shares), people)
                self.assertEqual(sum(shares), total)
                self.assertLessEqual(max(shares) - min(shares), 1)
                self.assertTrue(all(isinstance(s, int) for s in shares))

    def test_even_and_small(self):
        self.assertEqual(split_bill(90, 3), [30, 30, 30])
        self.assertEqual(split_bill(0, 2), [0, 0])
        self.assertEqual(split_bill(7, 1), [7])

    def test_errors(self):
        for args in [(-1, 2), (10, 0), (10, -3), (10.5, 2), (10, 2.0)]:
            with self.assertRaises(ValueError):
                split_bill(*args)


if __name__ == "__main__":
    unittest.main()
