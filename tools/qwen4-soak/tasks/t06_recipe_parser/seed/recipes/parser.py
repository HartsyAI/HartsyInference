"""Parser for the ``.recipe`` text format.

Format, line by line (leading and trailing whitespace on a line is ignored):

- Blank lines and lines starting with ``#`` are ignored.
- ``[recipe <name>]`` starts a new recipe. The name is the rest of the header, stripped; it must not be empty.
- ``serves = <n>``: optional, at most once per recipe; ``n`` is a positive integer. Default 1.
- ``ingredient: <name>, <qty> [unit]``: the text after ``ingredient:`` is split at its LAST comma. The left part,
  stripped, is the name (must not be empty). The right part is a number (int or decimal, e.g. ``2`` or ``2.5``,
  must be > 0) optionally followed by a unit, which is the rest of the text, stripped (``None`` when absent).
  Example: ``ingredient: olive oil, 30 ml`` -> Ingredient("olive oil", 30.0, "ml"); ``ingredient: eggs, 2`` ->
  Ingredient("eggs", 2.0, None).
- ``step: <text>``: appends a step (text stripped, must not be empty).

Errors: raise ``ParseError`` (a ValueError subclass) whose ``line`` attribute is the 1-based line number and whose
message contains ``line <n>``, for: a ``serves``/``ingredient``/``step`` line before any recipe header; any other
non-blank, non-comment line that is not one of the forms above; an empty recipe name; a recipe name used twice;
``serves`` that is not a positive integer or appears twice in one recipe; a bad ingredient quantity or an empty
ingredient name; an empty step.

``parse_recipes(text)`` returns the recipes in file order.
"""
from dataclasses import dataclass, field
from typing import List, Optional


class ParseError(ValueError):
    def __init__(self, line, message):
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass
class Ingredient:
    name: str
    qty: float
    unit: Optional[str]


@dataclass
class Recipe:
    name: str
    serves: int = 1
    ingredients: List[Ingredient] = field(default_factory=list)
    steps: List[str] = field(default_factory=list)


def parse_recipes(text):
    raise NotImplementedError
