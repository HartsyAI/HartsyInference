import unittest

from report.totals import average_by_category, load_rows, totals_by_category


class TotalsTests(unittest.TestCase):
    def test_amount_header(self):
        rows = load_rows(["category,amount\n", "food,10\n", "food,20\n", "rent,500\n"])
        self.assertEqual(totals_by_category(rows), {"food": 30.0, "rent": 500.0})
        self.assertEqual(average_by_category(rows), {"food": 15.0, "rent": 500.0})


if __name__ == "__main__":
    unittest.main()
