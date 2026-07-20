"""
Recovery for tool calls the model emitted as plain text.

Llama models served over an OpenAI-compatible API occasionally *describe*
a tool call in their message content instead of returning it in the
structured `tool_calls` field. Observed live, in three consecutive runs of
the same prompt:

    <function*scale_recipe{"from_servings": 4, ...}</function>
    <function(scale_recipe '{"from_servings": 4, ...}</function>

Note the syntax differs between attempts and matches no documented format
- it is the model imitating the shape of a function call rather than
using the API's mechanism.

Without handling, the user sees that raw markup as the assistant's answer
and the tool never runs. This module recognizes the pattern, extracts the
intended call, and hands it back in the same shape the API would have
produced - so the rest of the agent doesn't need to know this ever
happened.

This is deliberately a *fallback*, not a parser the system depends on:
correct structured tool calls remain the normal path, and recovery only
runs when there were none.
"""

import json
import logging
import re

logger = logging.getLogger(__name__)

# Matches the opening of a leaked call and captures the tool name. The
# separator between "function" and the name varies between attempts - `*`,
# `(`, `=`, `_`, and plain whitespace have all been observed - so any run
# of non-alphanumeric characters is accepted rather than pinning this to
# one variant. Underscore is treated as a separator too (rather than as
# part of the name), since `<function_scale_recipe` would otherwise be
# read as a call to a tool literally named "_scale_recipe".
_LEAKED_CALL_PATTERN = re.compile(
    r"<\s*function[^A-Za-z0-9]*(?P<name>[A-Za-z][A-Za-z0-9_]*)",
    re.IGNORECASE,
)


def _extract_json_object(text, start):
    """Return the first balanced {...} block at or after `start`, or None.

    A non-greedy regex like `\\{.*?\\}` would stop at the first closing
    brace and truncate any nested object, so the braces are matched by
    counting depth instead. String contents are tracked so a brace inside
    a JSON string value can't throw the count off.
    """
    opening = text.find("{", start)
    if opening == -1:
        return None

    depth = 0
    in_string = False
    escaped = False

    for index in range(opening, len(text)):
        char = text[index]

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[opening:index + 1]

    return None


def recover_tool_calls(content, known_tool_names):
    """Find tool calls the model wrote into its text content.

    Returns a list shaped exactly like the API's `tool_calls` (so callers
    can treat recovered and genuine calls identically), or an empty list
    if the content holds nothing recoverable.

    A call is only recovered when its name is one of `known_tool_names`.
    That guard is what keeps this from misfiring: a message that merely
    *discusses* functions, or names a tool that doesn't exist, is left
    alone as ordinary text.
    """
    if not content:
        return []

    recovered = []
    for match in _LEAKED_CALL_PATTERN.finditer(content):
        name = match.group("name")
        if name not in known_tool_names:
            continue

        raw_arguments = _extract_json_object(content, match.end())
        if raw_arguments is None:
            continue

        try:
            json.loads(raw_arguments)
        except json.JSONDecodeError:
            # Better to show the user the odd text than to invoke a tool
            # with arguments that were never successfully understood.
            logger.warning(
                "Found a leaked call to '%s' but its arguments were not valid JSON.",
                name,
                extra={"event": "tool_call_recovery_failed", "tool_name": name},
            )
            continue

        recovered.append({
            # The id only has to be unique within this turn - it exists so
            # each tool result can be matched back to its request.
            "id": f"recovered_{len(recovered)}",
            "type": "function",
            "function": {"name": name, "arguments": raw_arguments},
        })

    if recovered:
        logger.warning(
            "Recovered %d tool call(s) the model emitted as text",
            len(recovered),
            extra={
                "event": "tool_calls_recovered",
                "count": len(recovered),
                "tool_names": [c["function"]["name"] for c in recovered],
            },
        )

    return recovered
