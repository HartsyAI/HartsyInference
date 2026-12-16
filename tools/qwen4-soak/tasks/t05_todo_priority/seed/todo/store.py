"""In-memory todo items."""


class TodoStore:
    def __init__(self):
        self._items = []

    def add(self, title):
        """Add an item and return its id (ids start at 1)."""
        title = title.strip()
        if not title:
            raise ValueError("empty title")
        item = {"id": len(self._items) + 1, "title": title, "done": False}
        self._items.append(item)
        return item["id"]

    def complete(self, item_id):
        for item in self._items:
            if item["id"] == item_id:
                item["done"] = True
                return
        raise KeyError(item_id)

    def items(self, include_done=True):
        """The items in id order; ``include_done=False`` leaves out completed ones."""
        return [dict(item) for item in self._items if include_done or not item["done"]]
