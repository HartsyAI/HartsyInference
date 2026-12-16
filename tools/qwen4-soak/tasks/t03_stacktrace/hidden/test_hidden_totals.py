import os
import unittest

from report.totals import average_by_category, load_rows, totals_by_category

HERE = os.path.dirname(os.path.abspath(__file__))


class HiddenTotalsTests(unittest.TestCase):
    def test_amount_header_still_works(self):
        rows = load_rows(["category,amount\n", "food,10\n", "food,20\n", "rent,500\n"])
        self.assertEqual(totals_by_category(rows), {"food": 30.0, "rent": 500.0})
        self.assertEqual(average_by_category(rows), {"food": 15.0, "rent": 500.0})

    def test_legacy_value_header(self):
        rows = load_rows(["category,value\n", "food,12.50\n", "travel,40\n", "food,7.50\n"])
        self.assertEqual(totals_by_category(rows), {"food": 20.0, "travel": 40.0})
        self.assertEqual(average_by_category(rows), {"food": 10.0, "travel": 40.0})

    def test_empty_amounts_are_skipped(self):
        rows = load_rows(["category,amount\n", "food,10\n", "food,\n", "food,  \n", "office,\n"])
        self.assertEqual(totals_by_category(rows), {"food": 10.0})
        self.assertEqual(average_by_category(rows), {"food": 10.0})

    def test_spaces_around_amounts(self):
        rows = load_rows(["category,value\n", "food, 7.50 \n", "food,2.5\n"])
        self.assertEqual(totals_by_category(rows), {"food": 10.0})
        self.assertEqual(average_by_category(rows), {"food": 5.0})

    def test_march_file(self):
        path = os.path.join(HERE, "..", "data", "march.csv")
        with open(path, encoding="utf-8") as handle:
            rows = load_rows(handle.readlines())
        self.assertEqual(totals_by_category(rows), {"food": 20.0, "travel": 50.0})
        self.assertEqual(average_by_category(rows), {"food": 10.0, "travel": 25.0})


if __name__ == "__main__":
    unittest.main()
