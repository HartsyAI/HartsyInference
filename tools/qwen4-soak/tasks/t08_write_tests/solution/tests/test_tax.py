import unittest

from pricing.tax import compute_tax, round_money


class RoundMoneyTests(unittest.TestCase):
    def test_halves_round_up(self):
        self.assertEqual(round_money(0.125), 0.13)
        self.assertEqual(round_money(2.675), 2.68)
        self.assertEqual(round_money(0.135), 0.14)

    def test_plain(self):
        self.assertEqual(round_money(1.234), 1.23)
        self.assertEqual(round_money(5), 5.0)


class ComputeTaxTests(unittest.TestCase):
    def test_region_rates(self):
        self.assertEqual(compute_tax(100, "north"), 20.0)
        self.assertEqual(compute_tax(100, "south"), 15.0)
        self.assertEqual(compute_tax(100, "islands"), 5.0)

    def test_surcharge_boundary(self):
        self.assertEqual(compute_tax(999, "north"), 199.8)
        self.assertEqual(compute_tax(1000, "north"), 220.0)
        self.assertEqual(compute_tax(2000, "islands"), 140.0)

    def test_exempt(self):
        self.assertEqual(compute_tax(500, "south", exempt=True), 0.0)
        self.assertEqual(compute_tax(5000, "north", exempt=True), 0.0)

    def test_negative_amount(self):
        with self.assertRaises(ValueError):
            compute_tax(-0.01, "north")
        with self.assertRaises(ValueError):
            compute_tax(-5, "north", exempt=True)

    def test_unknown_region(self):
        with self.assertRaises(KeyError):
            compute_tax(10, "mars")
        with self.assertRaises(KeyError):
            compute_tax(10, "mars", exempt=True)

    def test_result_rounded(self):
        self.assertEqual(compute_tax(10.05, "south"), 1.51)


if __name__ == "__main__":
    unittest.main()
