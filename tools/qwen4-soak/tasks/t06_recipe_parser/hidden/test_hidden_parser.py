import os
import unittest

from recipes.parser import Ingredient, ParseError, parse_recipes

HERE = os.path.dirname(os.path.abspath(__file__))


class HiddenParserTests(unittest.TestCase):
    def test_example_file(self):
        with open(os.path.join(HERE, "..", "examples", "pancakes.recipe"), encoding="utf-8") as handle:
            recipes = parse_recipes(handle.read())
        self.assertEqual([r.name for r in recipes], ["Pancakes", "Lemon tea"])
        pancakes, tea = recipes
        self.assertEqual(pancakes.serves, 4)
        self.assertEqual(pancakes.ingredients, [Ingredient("flour", 200.0, "g"), Ingredient("milk", 300.0, "ml"),
                                                Ingredient("eggs", 2.0, None)])
        self.assertEqual(pancakes.steps, ["Whisk everything into a smooth batter.", "Fry ladlefuls in a hot pan."])
        self.assertEqual(tea.serves, 1)
        self.assertEqual(tea.ingredients, [Ingredient("black tea", 1.0, "bag"), Ingredient("lemon juice", 0.5, "tbsp")])

    def test_last_comma_and_multiword_unit(self):
        recipes = parse_recipes("[recipe X]\ningredient: salt, pepper, 1 big pinch\n  ingredient:   olive oil ,  30   ml  \n")
        self.assertEqual(recipes[0].ingredients, [Ingredient("salt, pepper", 1.0, "big pinch"), Ingredient("olive oil", 30.0, "ml")])

    def test_empty_input(self):
        self.assertEqual(parse_recipes(""), [])
        self.assertEqual(parse_recipes("# only a comment\n\n"), [])

    def assertErrorAt(self, text, line):
        with self.assertRaises(ParseError) as caught:
            parse_recipes(text)
        self.assertEqual(caught.exception.line, line)
        self.assertIn(f"line {line}", str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)

    def test_errors(self):
        self.assertErrorAt("step: orphan\n", 1)
        self.assertErrorAt("# c\n\n[recipe A]\nbogus line\n", 4)
        self.assertErrorAt("[recipe   ]\n", 1)
        self.assertErrorAt("[recipe A]\n[recipe A]\n", 2)
        self.assertErrorAt("[recipe A]\nserves = 0\n", 2)
        self.assertErrorAt("[recipe A]\nserves = two\n", 2)
        self.assertErrorAt("[recipe A]\nserves = 2\nserves = 3\n", 3)
        self.assertErrorAt("[recipe A]\ningredient: flour, lots\n", 2)
        self.assertErrorAt("[recipe A]\ningredient: flour 200 g\n", 2)
        self.assertErrorAt("[recipe A]\ningredient: , 2 g\n", 2)
        self.assertErrorAt("[recipe A]\ningredient: flour, -1 g\n", 2)
        self.assertErrorAt("[recipe A]\nstep:   \n", 2)


if __name__ == "__main__":
    unittest.main()
