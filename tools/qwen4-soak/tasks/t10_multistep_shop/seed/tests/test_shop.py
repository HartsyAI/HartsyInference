import unittest

from shop.cart import Cart
from shop.receipt import render


class ShopTests(unittest.TestCase):
    def test_receipt(self):
        cart = Cart()
        cart.add("tea", "2.50", qty=2)
        self.assertEqual(render(cart), "tea x2 @ $2.50\nTOTAL $5.00")


if __name__ == "__main__":
    unittest.main()
