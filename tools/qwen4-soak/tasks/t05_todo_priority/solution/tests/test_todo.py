import unittest

from todo.cli import run
from todo.store import TodoStore


class TodoTests(unittest.TestCase):
    def test_add_and_list(self):
        store = TodoStore()
        self.assertEqual(run(["add", "buy", "milk"], store), ["added 1"])
        run(["add", "walk", "dog"], store)
        run(["done", "1"], store)
        self.assertEqual(run(["list"], store), ["x 1: buy milk (normal)", "  2: walk dog (normal)"])

    def test_empty_title(self):
        with self.assertRaises(ValueError):
            TodoStore().add("   ")


if __name__ == "__main__":
    unittest.main()
