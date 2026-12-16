import inspect
import unittest

from billing import pricing


class HiddenPricingTests(unittest.TestCase):
    def test_behaviour_unchanged(self):
        self.assertEqual(pricing.invoice_total([(10.0, 2), (2.5, 4)], []), 30.0)
        self.assertEqual(pricing.invoice_total([(100.0, 1)], [("percent", 10), ("fixed", 5)]), 85.0)
        self.assertEqual(pricing.invoice_total([(100.0, 1)], [("fixed", 5), ("percent", 10)]), 85.5)
        self.assertEqual(pricing.invoice_total([(3.0, 1)], [("fixed", 10)]), 0.0)
        self.assertEqual(pricing.invoice_total([(0.1, 3)], []), 0.3)
        self.assertEqual(pricing.quote_total([(20.0, 3)], [("percent", 50)], validity_days=7), {"total": 30.0, "valid_days": 7})
        self.assertEqual(pricing.quote_total([(20.0, 1)], []), {"total": 20.0, "valid_days": 30})
        with self.assertRaises(ValueError):
            pricing.quote_total([(1.0, 1)], [("coupon", 1)])

    def test_helpers_exist_and_work(self):
        self.assertEqual(pricing.subtotal([(10.0, 2), (2.5, 4)]), 30.0)
        self.assertEqual(pricing.subtotal([]), 0.0)
        self.assertEqual(pricing.apply_discounts(100.0, [("percent", 10), ("fixed", 5)]), 85.0)
        self.assertEqual(pricing.apply_discounts(3.0, [("fixed", 10)]), 0.0)
        self.assertEqual(pricing.apply_discounts(10.005, []), round(10.005, 2))
        with self.assertRaises(ValueError):
            pricing.apply_discounts(1.0, [("coupon", 1)])

    def test_no_duplicated_logic(self):
        for fn in (pricing.invoice_total, pricing.quote_total):
            source = inspect.getsource(fn)
            self.assertIn("apply_discounts(", source, fn.__name__)
            self.assertIn("subtotal(", source, fn.__name__)
            self.assertNotIn('"percent"', source, fn.__name__)
            self.assertNotIn("'percent'", source, fn.__name__)


if __name__ == "__main__":
    unittest.main()
