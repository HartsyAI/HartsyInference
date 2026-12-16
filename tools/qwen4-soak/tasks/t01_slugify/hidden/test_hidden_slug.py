import unittest

from textutils.slug import slugify


class HiddenSlugifyTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")
        self.assertEqual(slugify("a--b__c"), "a-b-c")
        self.assertEqual(slugify("Version 2.0 Release"), "version-2-0-release")

    def test_accents_and_non_ascii(self):
        self.assertEqual(slugify("  Café au lait "), "cafe-au-lait")
        self.assertEqual(slugify("Ünïcödé — ok"), "unicode-ok")
        self.assertEqual(slugify("日本語"), "")

    def test_empty_results(self):
        self.assertEqual(slugify("---"), "")
        self.assertEqual(slugify(""), "")
        self.assertEqual(slugify("!!! ???"), "")

    def test_truncation_at_word_boundary(self):
        self.assertEqual(slugify("the quick brown fox jumps", max_len=15), "the-quick-brown")
        self.assertEqual(slugify("the quick brown fox jumps", max_len=14), "the-quick")
        self.assertEqual(slugify("ab-cdefghijkl", max_len=5), "ab")

    def test_truncation_without_dash(self):
        self.assertEqual(slugify("abcdefghijklmnop", max_len=5), "abcde")
        self.assertEqual(slugify("x" * 50), "x" * 40)

    def test_short_enough_is_unchanged(self):
        self.assertEqual(slugify("one two", max_len=7), "one-two")

    def test_never_ends_with_dash(self):
        for n in range(1, 30):
            out = slugify("alpha beta gamma delta epsilon", max_len=n)
            self.assertLessEqual(len(out), n)
            self.assertFalse(out.endswith("-"), out)
            self.assertFalse(out.startswith("-"), out)


if __name__ == "__main__":
    unittest.main()
