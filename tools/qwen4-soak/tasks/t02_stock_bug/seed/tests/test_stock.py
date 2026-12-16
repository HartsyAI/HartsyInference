import unittest

from inventory.stock import OutOfStock, Stock


class StockTests(unittest.TestCase):
    def test_add_and_count(self):
        s = Stock()
        s.add("apple", 3)
        s.add("apple", 2)
        self.assertEqual(s.count("apple"), 5)

    def test_low_stock_includes_threshold(self):
        s = Stock()
        s.add("a", 1)
        s.add("b", 2)
        s.add("c", 3)
        self.assertEqual(s.low_stock(2), ["a", "b"])

    def test_cannot_remove_more_than_available(self):
        s = Stock()
        s.add("pear", 2)
        with self.assertRaises(OutOfStock):
            s.remove("pear", 3)
        self.assertEqual(s.count("pear"), 2)


if __name__ == "__main__":
    unittest.main()
