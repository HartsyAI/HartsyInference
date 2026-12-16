"""A tiny command interface over TodoStore. ``run`` returns the output lines instead of printing them."""


def run(argv, store):
    if not argv:
        raise ValueError("no command")
    command, rest = argv[0], argv[1:]
    if command == "add":
        item_id = store.add(" ".join(rest))
        return [f"added {item_id}"]
    if command == "done":
        store.complete(int(rest[0]))
        return [f"completed {rest[0]}"]
    if command == "list":
        return [f"{'x' if item['done'] else ' '} {item['id']}: {item['title']}" for item in store.items()]
    raise ValueError(f"unknown command {command!r}")
