"""In-memory todo items."""

PRIORITIES = ("high", "normal", "low")


class TodoStore:
    def __init__(self):
        self._items = []

    def add(self, title, priority="normal"):
        """Add an item and return its id (ids start at 1)."""
        title = title.strip()
        if not title:
            raise ValueError("empty title")
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority {priority!r}")
        item = {"id": len(self._items) + 1, "title": title, "done": False, "priority": priority}
        self._items.append(item)
        return item["id"]

    def complete(self, item_id):
        for item in self._items:
            if item["id"] == item_id:
                item["done"] = True
                return
        raise KeyError(item_id)

    def items(self, include_done=True):
        """The items by priority (high first), then id; ``include_done=False`` leaves out completed ones."""
        chosen = [dict(item) for item in self._items if include_done or not item["done"]]
        return sorted(chosen, key=lambda item: (PRIORITIES.index(item["priority"]), item["id"]))
