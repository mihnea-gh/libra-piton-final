"""
Recipe Scaler Tool.

Rescales a list of ingredients from one serving count to another. Like
unit conversion, this is arithmetic the model shouldn't be trusted to do
by hand across a dozen lines - it's exactly the kind of repetitive
calculation where a model slips on line 9 of 12.

The tool handles the numbers; the model still handles the judgement
(seasoning and cooking times don't scale linearly, which the tool says
explicitly in its output so that caveat reaches the user).
"""

import re
from fractions import Fraction

from .tool import Tool

# Matches a leading quantity on an ingredient line. The alternatives are
# ordered longest-form-first because regex alternation is first-match-wins:
# if plain `\d+` came first, "1/2" would match just the "1" and leave "/2"
# stranded in the ingredient name, and "0.75" would match just the "0".
_QUANTITY_PATTERN = re.compile(
    r"^\s*(?P<quantity>"
    r"\d+\s+\d+\s*/\s*\d+"   # mixed number: "1 1/2"
    r"|\d+\s*/\s*\d+"        # fraction:     "1/2"
    r"|\d*\.\d+"             # decimal:      "0.75"
    r"|\d+"                  # integer:      "200"
    r")\s*(?P<rest>.*)$"
)

MAX_SERVINGS = 1000


def _parse_quantity(line):
    """Pull a leading quantity off an ingredient line.

    Returns (quantity, remainder) or (None, line) when the line doesn't
    start with a number - "salt to taste" has nothing to scale, and must
    pass through untouched rather than being dropped or mangled.
    """
    match = _QUANTITY_PATTERN.match(line)
    if not match:
        return None, line

    # Normalize "1 / 2" to "1/2" so the only remaining whitespace is the
    # one separating the whole part of a mixed number from its fraction.
    raw = re.sub(r"\s*/\s*", "/", match.group("quantity"))

    total = Fraction(0)
    for part in raw.split():
        total += Fraction(part)

    return total, match.group("rest").strip()


def _format_quantity(quantity):
    """Render a scaled amount the way a recipe would write it.

    Common kitchen fractions stay fractions (3/4 cup reads better than
    0.75 cup); anything else becomes a tidy decimal.
    """
    if quantity == int(quantity):
        return str(int(quantity))

    if quantity.denominator in (2, 3, 4, 8):
        whole = quantity.numerator // quantity.denominator
        remainder = quantity - whole
        if whole:
            return f"{whole} {remainder.numerator}/{remainder.denominator}"
        return f"{quantity.numerator}/{quantity.denominator}"

    return f"{round(float(quantity), 2):g}"


def scale_recipe(ingredients, from_servings, to_servings):
    """Scale each ingredient line by to_servings / from_servings."""
    try:
        from_servings = int(from_servings)
        to_servings = int(to_servings)
    except (TypeError, ValueError):
        raise ValueError("Serving counts must be whole numbers.")

    if from_servings <= 0 or to_servings <= 0:
        raise ValueError("Serving counts must be greater than zero.")
    if from_servings > MAX_SERVINGS or to_servings > MAX_SERVINGS:
        raise ValueError(f"Serving counts above {MAX_SERVINGS} are not supported.")

    if not ingredients or not ingredients.strip():
        raise ValueError("No ingredients given to scale.")

    factor = Fraction(to_servings, from_servings)

    scaled_lines = []
    for line in ingredients.splitlines():
        if not line.strip():
            continue

        quantity, rest = _parse_quantity(line.strip())
        if quantity is None:
            scaled_lines.append(f"{line.strip()} (unchanged)")
        else:
            scaled_lines.append(f"{_format_quantity(quantity * factor)} {rest}".strip())

    header = f"Scaled from {from_servings} to {to_servings} servings (x{float(factor):g}):"
    footer = (
        "Note: seasoning, and especially cooking times and pan sizes, do not "
        "scale linearly - adjust by taste and check doneness."
    )
    return "\n".join([header, *scaled_lines, footer])


recipe_scaler_tool = Tool(
    name="scale_recipe",
    description=(
        "Rescale a list of recipe ingredients from one number of servings to "
        "another. Use this whenever the user asks to make more or fewer "
        "portions, instead of doing the arithmetic yourself."
    ),
    parameters={
        "type": "object",
        "properties": {
            "ingredients": {
                "type": "string",
                "description": (
                    "The ingredient list, one ingredient per line, each "
                    "starting with its quantity, e.g. '200 g flour\\n2 eggs'"
                ),
            },
            "from_servings": {
                "type": "integer",
                "description": "How many servings the original recipe makes",
            },
            "to_servings": {
                "type": "integer",
                "description": "How many servings are wanted",
            },
        },
        "required": ["ingredients", "from_servings", "to_servings"],
    },
    callback=scale_recipe,
)
