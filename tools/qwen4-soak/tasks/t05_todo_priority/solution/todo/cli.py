"""A tiny command interface over TodoStore. ``run`` returns the output lines instead of printing them."""


def _take_priority(words):
    """Removes ``--priority <p>`` from ``words``; returns (priority or None, remaining words)."""
    rest = list(words)
    if "--priority" not in rest:
        return None, rest
    at = rest.index("--priority")
    if at + 1 >= len(rest):
        raise ValueError("--priority needs a value")
    priority = rest[at + 1]
    del rest[at:at + 2]
    return priority, rest


def run(argv, store):
    if not argv:
        raise ValueError("no command")
    command, rest = argv[0], argv[1:]
    if command == "add":
        priority, words = _take_priority(rest)
        item_id = store.add(" ".join(words), priority=priority or "normal")
        return [f"added {item_id}"]
    if command == "done":
        store.complete(int(rest[0]))
        return [f"completed {rest[0]}"]
    if command == "list":
        priority, _ = _take_priority(rest)
        return [f"{'x' if item['done'] else ' '} {item['id']}: {item['title']} ({item['priority']})"
                for item in store.items() if priority is None or item["priority"] == priority]
    raise ValueError(f"unknown command {command!r}")
