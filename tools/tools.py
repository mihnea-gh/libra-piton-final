"""
Tool registry.

To add a new tool: define it in its own module (see lucky_number_tool.py
for the pattern - a plain function plus a Tool(...) instance describing
it), import it below, and append it to this list. Nothing else needs to
change - Agent builds its {name: tool} lookup from whatever is in `tools`.
"""

from .lucky_number_tool import lucky_number_tool

tools = [
    lucky_number_tool
]
