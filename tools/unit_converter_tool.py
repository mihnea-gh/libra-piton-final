"""
Unit Converter Tool.

Converts between the mass, volume, and temperature units that actually
come up in cooking. This is a good example of work that should *not* be
left to the language model: unit conversion is exact arithmetic, and a
model doing it in its head will occasionally be confidently wrong. A tool
makes it deterministic and auditable.
"""

from .tool import Tool

# Every unit maps to a canonical base unit for its dimension (grams for
# mass, millilitres for volume). Converting is then always the same two
# steps - to base, then out of base - instead of needing a conversion
# entry for every possible pair of units.
_MASS_TO_GRAMS = {
    "mg": 0.001,
    "g": 1.0,
    "kg": 1000.0,
    "oz": 28.349523125,
    "lb": 453.59237,
}

_VOLUME_TO_ML = {
    "ml": 1.0,
    "l": 1000.0,
    "tsp": 4.92892159375,
    "tbsp": 14.78676478125,
    "floz": 29.5735295625,
    "cup": 236.5882365,
    "pint": 473.176473,
    "quart": 946.352946,
    "gallon": 3785.411784,
}

# The model (and the user) will not reliably type the canonical spelling,
# so plural and long forms are normalized to it.
_ALIASES = {
    "milligram": "mg", "milligrams": "mg",
    "gram": "g", "grams": "g", "gr": "g",
    "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "ounce": "oz", "ounces": "oz",
    "pound": "lb", "pounds": "lb", "lbs": "lb",
    "millilitre": "ml", "millilitres": "ml",
    "milliliter": "ml", "milliliters": "ml",
    "litre": "l", "litres": "l", "liter": "l", "liters": "l",
    "teaspoon": "tsp", "teaspoons": "tsp", "tsps": "tsp",
    "tablespoon": "tbsp", "tablespoons": "tbsp", "tbsps": "tbsp", "tbs": "tbsp",
    "fl oz": "floz", "fluid ounce": "floz", "fluid ounces": "floz",
    "cups": "cup",
    "pints": "pint",
    "quarts": "quart",
    "gallons": "gallon",
    "celsius": "c", "centigrade": "c", "degc": "c", "°c": "c",
    "fahrenheit": "f", "degf": "f", "°f": "f",
}

_TEMPERATURE_UNITS = {"c", "f"}


def _normalize(unit):
    unit = (unit or "").strip().lower().replace(".", "")
    return _ALIASES.get(unit, unit)


def _dimension_of(unit):
    if unit in _MASS_TO_GRAMS:
        return "mass"
    if unit in _VOLUME_TO_ML:
        return "volume"
    if unit in _TEMPERATURE_UNITS:
        return "temperature"
    return None


def _convert_temperature(value, from_unit, to_unit):
    if from_unit == to_unit:
        return value
    if from_unit == "c":
        return value * 9 / 5 + 32
    return (value - 32) * 5 / 9


def convert_units(value, from_unit, to_unit):
    """Convert `value` from one cooking unit to another.

    Raises ValueError with an explanatory message on bad input. The Agent
    catches tool exceptions and feeds the message back to the model, so a
    clear message here becomes a clear correction the model can act on -
    it can retry with a valid unit instead of guessing.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{value}' is not a number.")

    source = _normalize(from_unit)
    target = _normalize(to_unit)

    source_dimension = _dimension_of(source)
    target_dimension = _dimension_of(target)

    if source_dimension is None:
        raise ValueError(f"Unknown unit '{from_unit}'.")
    if target_dimension is None:
        raise ValueError(f"Unknown unit '{to_unit}'.")

    if source_dimension != target_dimension:
        # Volume-to-mass depends on the ingredient's density (a cup of
        # flour and a cup of honey weigh very different amounts), so
        # refusing is more honest than inventing a factor.
        raise ValueError(
            f"Cannot convert {source_dimension} to {target_dimension} "
            f"({from_unit} -> {to_unit}). Converting volume to weight needs "
            "the ingredient's density, which differs per ingredient."
        )

    if source_dimension == "temperature":
        result = _convert_temperature(value, source, target)
    else:
        table = _MASS_TO_GRAMS if source_dimension == "mass" else _VOLUME_TO_ML
        result = value * table[source] / table[target]

    # Round to a precision that is useful in a kitchen: nobody measures
    # 236.5882365 ml, and a 12-decimal answer reads as false precision.
    rounded = round(result, 2)
    return f"{value:g} {source} = {rounded:g} {target}"


unit_converter_tool = Tool(
    name="convert_units",
    description=(
        "Convert between cooking units of mass (mg, g, kg, oz, lb), volume "
        "(ml, l, tsp, tbsp, floz, cup, pint, quart, gallon), or temperature "
        "(c, f). Use this for any numeric conversion instead of calculating "
        "it yourself."
    ),
    parameters={
        "type": "object",
        "properties": {
            "value": {
                "type": "number",
                "description": "The numeric amount to convert, e.g. 2.5",
            },
            "from_unit": {
                "type": "string",
                "description": "Unit to convert from, e.g. 'cup', 'oz', 'f'",
            },
            "to_unit": {
                "type": "string",
                "description": "Unit to convert to, e.g. 'ml', 'g', 'c'",
            },
        },
        "required": ["value", "from_unit", "to_unit"],
    },
    callback=convert_units,
)
