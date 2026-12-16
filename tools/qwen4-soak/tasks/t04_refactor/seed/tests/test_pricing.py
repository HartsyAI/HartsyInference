import unittest

from billing.pricing import invoice_total, quote_total


class PricingTests(unittest.TestCase):
    def test_invoice_no_discount(self):
        self.assertEqual(invoice_total([(10.0, 2), (2.5, 4)], []), 30.0)

    def test_invoice_percent_then_fixed(self):
        self.assertEqual(invoice_total([(100.0, 1)], [("percent", 10), ("fixed", 5)]), 85.0)

    def test_invoice_floor_at_zero(self):
        self.assertEqual(invoice_total([(3.0, 1)], [("fixed", 10)]), 0.0)

    def test_quote(self):
        self.assertEqual(quote_total([(20.0, 3)], [("percent", 50)], validity_days=7), {"total": 30.0, "valid_days": 7})

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            invoice_total([(1.0, 1)], [("coupon", 1)])


if __name__ == "__main__":
    unittest.main()
