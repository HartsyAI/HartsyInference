import unittest

from legacy import ledger


class LedgerSmokeTests(unittest.TestCase):
    def test_canonical_code(self):
        self.assertEqual(ledger.normalize_account_code("ABC-1234"), "ABC-1234")

    def test_posting(self):
        journal = []
        ledger.post_entry(journal, "ABC-1234", 12)
        self.assertEqual(ledger.account_balance(journal, "ABC-1234"), 12.0)

    def test_fee(self):
        self.assertEqual(ledger.fee_for_gold(1000), 8.2)


if __name__ == "__main__":
    unittest.main()
