import unittest

from todo.cli import run
from todo.store import TodoStore


class HiddenTodoTests(unittest.TestCase):
    def test_store_default_and_validation(self):
        store = TodoStore()
        store.add("a")
        self.assertEqual(store.items()[0]["priority"], "normal")
        with self.assertRaises(ValueError):
            store.add("b", priority="urgent")
        with self.assertRaises(ValueError):
            store.add("  ", priority="high")

    def test_store_ordering(self):
        store = TodoStore()
        store.add("one", priority="low")
        store.add("two")
        store.add("three", priority="high")
        store.add("four", priority="low")
        store.add("five", priority="high")
        self.assertEqual([i["title"] for i in store.items()], ["three", "five", "two", "one", "four"])
        store.complete(3)
        self.assertEqual([i["title"] for i in store.items(include_done=False)], ["five", "two", "one", "four"])

    def test_cli_add_with_priority_anywhere(self):
        store = TodoStore()
        self.assertEqual(run(["add", "--priority", "high", "pay", "rent"], store), ["added 1"])
        self.assertEqual(run(["add", "call", "--priority", "low", "mom"], store), ["added 2"])
        self.assertEqual(run(["add", "water", "plants"], store), ["added 3"])
        items = {i["id"]: i for i in store.items()}
        self.assertEqual((items[1]["title"], items[1]["priority"]), ("pay rent", "high"))
        self.assertEqual((items[2]["title"], items[2]["priority"]), ("call mom", "low"))
        self.assertEqual((items[3]["title"], items[3]["priority"]), ("water plants", "normal"))

    def test_cli_list_format_and_filter(self):
        store = TodoStore()
        run(["add", "buy", "milk", "--priority", "low"], store)
        run(["add", "--priority", "high", "pay", "rent"], store)
        run(["add", "walk", "dog"], store)
        run(["done", "1"], store)
        self.assertEqual(run(["list"], store), ["  2: pay rent (high)", "  3: walk dog (normal)", "x 1: buy milk (low)"])
        self.assertEqual(run(["list", "--priority", "low"], store), ["x 1: buy milk (low)"])
        self.assertEqual(run(["list", "--priority", "normal"], store), ["  3: walk dog (normal)"])

    def test_cli_bad_priority(self):
        with self.assertRaises(ValueError):
            run(["add", "--priority", "urgent", "x"], TodoStore())


if __name__ == "__main__":
    unittest.main()
