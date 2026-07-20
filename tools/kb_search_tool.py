"""
Knowledge Base Search Tool.

Lets the model search the knowledge base *on demand*, with a query of its
own choosing.

This is different from the automatic retrieval in `Agent.process_message`,
which always searches using the user's raw message. That covers the common
case, but it has a blind spot: if the user asks "and what about the sauce
for it?", the raw message is a poor search query - it has no idea what
"it" refers to. The model does. With this tool it can search for what it
actually needs ("bechamel sauce technique") rather than what was literally
typed.

The two mechanisms are complementary, not redundant: automatic retrieval
is free and always-on; this tool is opt-in and costs an extra round trip,
but is far more precise when the conversation has drifted from the words
in the last message.

This module is also the reason tool *discovery* supports factories: unlike
the other tools, this one cannot be built at import time because it needs
a live Retriever. It exposes `build_tool(services)` instead of a
module-level Tool, and the discovery layer supplies the dependency.
"""

import logging

from config import RETRIEVAL_TOP_K
from .tool import Tool

logger = logging.getLogger(__name__)

MAX_RESULTS = 5


def build_tool(services):
    """Build the search tool, bound to the retriever in `services`.

    Returns None when no retriever is available - discovery treats that as
    "this tool isn't applicable right now" and simply doesn't register it,
    rather than registering a tool that would fail on every call.
    """
    retriever = (services or {}).get("retriever")
    if retriever is None:
        logger.info("No retriever available - skipping the knowledge base search tool.")
        return None

    def search_knowledge_base(query, max_results=RETRIEVAL_TOP_K):
        try:
            max_results = max(1, min(int(max_results), MAX_RESULTS))
        except (TypeError, ValueError):
            max_results = RETRIEVAL_TOP_K

        entries = retriever.search(query, top_k=max_results)

        if not entries:
            # An explicit "nothing found" is a genuinely useful answer: it
            # tells the model to fall back to general knowledge and say so,
            # instead of assuming the search silently failed.
            return (
                f"No knowledge base entry matched '{query}'. "
                "Nothing relevant is stored about this - answer from general "
                "knowledge and say that it isn't from a stored recipe."
            )

        return "\n\n".join(
            f"[{entry['id']}, relevance {entry['score']:.2f}]\n{entry['text']}"
            for entry in entries
        )

    return Tool(
        name="search_knowledge_base",
        description=(
            "Search Chef Basil's stored recipes, techniques, and facts using "
            "your own search phrase. Use this when the user's message alone "
            "is a poor search query - for example when they refer back to "
            "something discussed earlier, or when you need a specific detail "
            "that automatic retrieval did not surface."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "What to search for, phrased as a descriptive topic, "
                        "e.g. 'bechamel sauce ratio' or 'knife sharpening angle'"
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": f"How many entries to return (1-{MAX_RESULTS})",
                },
            },
            "required": ["query"],
        },
        callback=search_knowledge_base,
    )
