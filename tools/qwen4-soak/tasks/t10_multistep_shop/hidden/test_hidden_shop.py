import os
import unittest

from shop import helpers
from shop.cart import Cart
from shop.currency import to_cents
from shop.receipt import render
from shop.report import daily_report

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


class HiddenShopTests(unittest.TestCase):
    def test_renamed_everywhere(self):
        self.assertTrue(hasattr(helpers, "format_price"))
        self.assertFalse(hasattr(helpers, "fmt_price"))
        offenders = []
        for folder, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                if name.endswith((".py", ".md")) and not name.startswith("test_hidden"):
                    with open(os.path.join(folder, name), encoding="utf-8") as handle:
                        if "fmt_price" in handle.read():
                            offenders.append(name)
        self.assertEqual(offenders, [])

    def test_readme_mentions_new_names(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("format_price", text)
        self.assertIn("to_cents", text)

    def test_format_price(self):
        self.assertEqual(helpers.format_price(1234), "$12.34")
        self.assertEqual(helpers.format_price(5), "$0.05")
        self.assertEqual(helpers.format_price(0), "$0.00")
        self.assertEqual(helpers.format_price(-150), "-$1.50")
        self.assertEqual(helpers.format_price(-5), "-$0.05")

    def test_to_cents(self):
        for text, cents in [("12.5", 1250), ("12.50", 1250), ("$3", 300), ("0.07", 7), (" 4.20 ", 420), ("19.99", 1999), ("0", 0)]:
            self.assertEqual(to_cents(text), cents, text)
            self.assertIsInstance(to_cents(text), int)
        for bad in ["12.345", "abc", "", "-1", "1.2.3", "$", "1e3"]:
            with self.assertRaises(ValueError, msg=bad):
                to_cents(bad)

    def test_cart_uses_exact_cents(self):
        cart = Cart()
        for _ in range(3):
            cart.add("gum", "0.10")
        cart.add("pen", "$1.15", qty=2)
        self.assertEqual(cart.total_cents(), 260)
        self.assertEqual(cart.summary(), "4 lines, total $2.60")
        with self.assertRaises(ValueError):
            cart.add("bad", "1.234")

    def test_receipt_and_report(self):
        cart = Cart()
        cart.add("tea", "2.50", qty=2)
        self.assertEqual(render(cart), "tea x2 @ $2.50\nTOTAL $5.00")
        self.assertEqual(daily_report({"tue": [500, -650], "mon": [1999]}), ["mon: $19.99", "tue: -$1.50"])


if __name__ == "__main__":
    unittest.main()
