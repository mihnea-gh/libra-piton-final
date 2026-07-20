"""
Dynamic tool discovery.

Replaces the hand-maintained list that used to live in `tools/tools.py`.
Every module in this package is imported and scanned; adding a tool is now
*only* creating a file, with no second place to remember to update.

Two ways for a module to publish a tool:

1. **Module-level `Tool` instance** - for tools that need nothing from the
   application (see `unit_converter_tool.py`).
2. **A `build_tool(services)` factory** - for tools that need a live
   dependency, such as `kb_search_tool.py` needing the Retriever. The
   factory may return None to opt out when its dependency is unavailable.

The factory form is what keeps discovery from forcing every tool to be
constructible at import time, which would otherwise rule out any tool that
depends on application state.
"""

import importlib
import logging
import pkgutil

from .tool import Tool

logger = logging.getLogger(__name__)

# Infrastructure modules, not tools - they define the machinery discovery
# itself uses, so scanning them would be circular.
_EXCLUDED_MODULES = {"tool", "registry"}


def _tools_from_module(module, services):
    """Extract every tool a single module publishes."""
    if hasattr(module, "build_tool"):
        tool = module.build_tool(services)
        # None is a legitimate answer: "my dependency isn't available".
        return [tool] if tool is not None else []

    return [value for value in vars(module).values() if isinstance(value, Tool)]


def discover_tools(services=None):
    """Import every module in this package and collect the tools it defines.

    A module that fails to import is logged and skipped rather than
    aborting startup: one broken tool file should cost you that tool, not
    the entire assistant.
    """
    discovered = {}

    # `__path__` lives on the package, not on this module inside it, so the
    # package object has to be imported to ask it where its modules are.
    package = importlib.import_module(__package__)

    for module_info in pkgutil.iter_modules(package.__path__):
        name = module_info.name
        if name.startswith("_") or name in _EXCLUDED_MODULES:
            continue

        try:
            module = importlib.import_module(f"{__package__}.{name}")
            found = _tools_from_module(module, services)
        except Exception as exc:
            logger.error(
                "Skipping tool module '%s': %s",
                name,
                exc,
                extra={"event": "tool_module_failed", "module": name},
            )
            continue

        for tool in found:
            if tool.name in discovered:
                # Two tools sharing a name would make the Agent's
                # {name: tool} lookup silently pick one at random, so it's
                # surfaced loudly instead.
                logger.warning(
                    "Duplicate tool name '%s' in module '%s' - keeping the first.",
                    tool.name,
                    name,
                    extra={"event": "duplicate_tool", "tool_name": tool.name},
                )
                continue
            discovered[tool.name] = tool

    # Sorted so the tool list sent to the model is stable between runs -
    # an unstable ordering would change the prompt for no reason and
    # defeat any prompt caching.
    tools = [discovered[name] for name in sorted(discovered)]

    logger.info(
        "discovered %d tools",
        len(tools),
        extra={"event": "tools_discovered", "tool_names": sorted(discovered)},
    )
    return tools
