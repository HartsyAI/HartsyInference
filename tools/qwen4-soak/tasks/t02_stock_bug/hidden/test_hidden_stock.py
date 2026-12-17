import unittest

from inventory.stock import OutOfStock, Stock


class HiddenStockTests(unittest.TestCase):
    def test_remove_exact_amount_leaves_zero(self):
        s = Stock()
        s.add("x", 4)
        s.remove("x", 4)
        self.assertEqual(s.count("x"), 0)
        self.assertEqual(s.low_stock(0), ["x"])

    def test_remove_one_too_many_raises_and_keeps_count(self):
        s = Stock()
        s.add("x", 4)
        with self.assertRaises(OutOfStock):
            s.remove("x", 5)
        self.assertEqual(s.count("x"), 4)

    def test_remove_unknown_sku(self):
        with self.assertRaises(OutOfStock):
            Stock().remove("ghost", 1)

    def test_low_stock_boundary_and_order(self):
        s = Stock()
        for sku, n in [("d", 5), ("b", 2), ("a", 1), ("c", 3)]:
            s.add(sku, n)
        self.assertEqual(s.low_stock(2), ["a", "b"])
        self.assertEqual(s.low_stock(3), ["a", "b", "c"])
        self.assertEqual(s.low_stock(0), [])

    def test_invalid_quantities(self):
        s = Stock()
        with self.assertRaises(ValueError):
            s.add("x", 0)
        with self.assertRaises(ValueError):
            s.remove("x", -1)


if __name__ == "__main__":
    unittest.main()
