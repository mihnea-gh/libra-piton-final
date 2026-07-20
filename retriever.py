"""
Retrieval layer.

Combines the Facts and Procedures registries into a single searchable
pool and decides what counts as "relevant enough" to hand to the LLM.
"""

import logging

from config import MIN_SIMILARITY_THRESHOLD, RETRIEVAL_TOP_K
from errors import EmbeddingsUnavailableError

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, embeddings_client, facts_registry, procedures_registry):
        self.embeddings_client = embeddings_client
        self.facts_registry = facts_registry
        self.procedures_registry = procedures_registry

    def search(self, user_question, top_k=RETRIEVAL_TOP_K, min_score=MIN_SIMILARITY_THRESHOLD):
        """Return the knowledge base entries most relevant to a question.

        Merges Facts and Procedures into one pool (semantic_search doesn't
        care which registry an entry came from), ranks them, then drops
        anything below min_score - a low score means "nothing useful was
        found," which is a real, expected outcome for off-topic questions.

        If Ollama itself is unreachable, that's treated the same way as
        "nothing relevant was found" (an empty list) rather than crashing
        the whole conversation - the fallback strategy for "no knowledge
        available" already covers this case correctly either way.
        """
        entries = self.facts_registry.all_entries() + self.procedures_registry.all_entries()

        try:
            ranked = self.embeddings_client.semantic_search(user_question, entries, top_k=top_k)
        except EmbeddingsUnavailableError as exc:
            logger.warning("Retrieval unavailable, continuing without it: %s", exc)
            return []

        return [entry for entry in ranked if entry["score"] >= min_score]
