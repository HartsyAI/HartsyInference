"""Slug helpers for the blog exporter."""


def slugify(text: str, max_len: int = 40) -> str:
    """Turn ``text`` into a URL slug.

    Rules:
    - Accented letters are folded to ASCII (``"Café"`` -> ``"cafe"``); other non-ASCII characters are dropped.
    - The result is lowercase.
    - Every run of characters that are not ASCII letters or digits becomes a single ``-``.
    - The result has no leading or trailing ``-``.
    - If the slug is longer than ``max_len``, it is cut at the last ``-`` at or before position ``max_len`` so that no
      word is split, and that ``-`` is dropped; if there is no such ``-``, it is cut at exactly ``max_len`` characters.
    - An input with no ASCII letters or digits gives ``""``.

    >>> slugify("Hello, World!")
    'hello-world'
    >>> slugify("the quick brown fox jumps", max_len=15)
    'the-quick-brown'
    """
    raise NotImplementedError
