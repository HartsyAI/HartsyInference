import unittest

from recipes.parser import parse_recipes


class ParserTests(unittest.TestCase):
    def test_minimal(self):
        recipes = parse_recipes("[recipe Toast]\nstep: Toast the bread.\n")
        self.assertEqual(len(recipes), 1)
        self.assertEqual(recipes[0].name, "Toast")
        self.assertEqual(recipes[0].steps, ["Toast the bread."])


if __name__ == "__main__":
    unittest.main()
