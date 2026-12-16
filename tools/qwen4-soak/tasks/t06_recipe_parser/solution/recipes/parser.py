"""Parser for the ``.recipe`` text format (see the task for the full description)."""
import re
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


_HEADER = re.compile(r"^\[recipe(?:\s+(.*))?\]$")
_SERVES = re.compile(r"^serves\s*=\s*(.*)$")
_QTY = re.compile(r"^(\d+(?:\.\d+)?)(?:\s+(.*))?$")


def parse_recipes(text):
    recipes = []
    names = set()
    current = None
    serves_seen = False
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        header = _HEADER.match(line)
        if header:
            name = (header.group(1) or "").strip()
            if not name:
                raise ParseError(number, "empty recipe name")
            if name in names:
                raise ParseError(number, f"duplicate recipe {name!r}")
            names.add(name)
            current = Recipe(name)
            recipes.append(current)
            serves_seen = False
            continue
        serves = _SERVES.match(line)
        if serves or line.startswith("ingredient:") or line.startswith("step:"):
            if current is None:
                raise ParseError(number, "line outside a recipe")
        if serves:
            value = serves.group(1).strip()
            if serves_seen:
                raise ParseError(number, "serves given twice")
            if not value.isdigit() or int(value) <= 0:
                raise ParseError(number, f"bad serves {value!r}")
            current.serves = int(value)
            serves_seen = True
        elif line.startswith("ingredient:"):
            body = line[len("ingredient:"):]
            if "," not in body:
                raise ParseError(number, "ingredient needs '<name>, <qty> [unit]'")
            name, amount = body.rsplit(",", 1)
            name = name.strip()
            match = _QTY.match(amount.strip())
            if not name:
                raise ParseError(number, "empty ingredient name")
            if not match or float(match.group(1)) <= 0:
                raise ParseError(number, f"bad quantity {amount.strip()!r}")
            unit = (match.group(2) or "").strip() or None
            current.ingredients.append(Ingredient(name, float(match.group(1)), unit))
        elif line.startswith("step:"):
            step = line[len("step:"):].strip()
            if not step:
                raise ParseError(number, "empty step")
            current.steps.append(step)
        else:
            raise ParseError(number, f"unrecognised line {line!r}")
    return recipes
