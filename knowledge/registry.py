"""
Knowledge base registries.

A registry turns raw knowledge base files on disk (JSON facts, markdown
procedures) into a normalized in-memory list of entries:

    {"id": ..., "text": ..., "metadata": {...}}

The registry is the queryable structure the retriever searches — the raw
files under knowledge/ remain the human-editable source of truth, while the
registry is what gets embedded and ranked at runtime.
"""

import json
import logging
import os

from errors import EmbeddingsUnavailableError
from knowledge.chunker import chunk_markdown

logger = logging.getLogger(__name__)


class KnowledgeRegistry:
    """Base class for a knowledge base registry."""

    def __init__(self):
        self.entries = []

    def load(self):
        """Populate self.entries from disk. Implemented by subclasses."""
        raise NotImplementedError

    def all_entries(self):
        return self.entries

    def build_embeddings(self, embeddings_client):
        """Compute and attach an embedding vector to every entry.

        If the embeddings service goes away partway through, indexing stops
        rather than crashing startup: entries already embedded stay usable,
        the rest simply have no "embedding" key and are skipped by
        semantic_search. A degraded knowledge base is still better than an
        application that refuses to start, and the existing "nothing
        relevant found" fallback already covers the empty case correctly.
        """
        for entry in self.entries:
            try:
                entry["embedding"] = embeddings_client.get_embedding(entry["text"])
            except EmbeddingsUnavailableError as exc:
                logger.warning(
                    "Embeddings unavailable while indexing %s - "
                    "continuing with a partially indexed knowledge base: %s",
                    self.__class__.__name__,
                    exc,
                )
                break


class FactsRegistry(KnowledgeRegistry):
    """Loads atomic facts from knowledge/facts/facts.json.

    Facts are already short, self-contained statements, so each fact
    becomes exactly one registry entry — no chunking needed.
    """

    def __init__(self, facts_path=None):
        super().__init__()
        self.facts_path = facts_path or os.path.join(
            os.path.dirname(__file__), "facts", "facts.json"
        )

    def load(self):
        try:
            with open(self.facts_path, "r", encoding="utf-8") as f:
                facts = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not load facts from %s: %s", self.facts_path, exc)
            self.entries = []
            return self.entries

        self.entries = [
            {
                "id": fact["id"],
                "text": fact["text"],
                "metadata": {
                    "type": "fact",
                    "category": fact.get("category", "general"),
                },
            }
            for fact in facts
        ]
        return self.entries


class ProceduresRegistry(KnowledgeRegistry):
    """Loads and chunks procedure documents (recipes, techniques).

    Unlike facts, procedures are long, multi-section documents, so each
    file is split into several chunks via `chunk_markdown` and every chunk
    becomes its own registry entry.
    """

    def __init__(self, procedures_dir=None):
        super().__init__()
        self.procedures_dir = procedures_dir or os.path.join(
            os.path.dirname(__file__), "procedures"
        )

    def load(self):
        self.entries = []

        try:
            filenames = sorted(os.listdir(self.procedures_dir))
        except OSError as exc:
            logger.warning(
                "Could not list procedures directory %s: %s", self.procedures_dir, exc
            )
            return self.entries

        for filename in filenames:
            if not filename.endswith(".md"):
                continue

            path = os.path.join(self.procedures_dir, filename)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except OSError as exc:
                logger.warning("Skipping unreadable procedure file %s: %s", path, exc)
                continue

            source_id = os.path.splitext(filename)[0]
            for chunk in chunk_markdown(text, source_id):
                chunk["metadata"]["type"] = "procedure"
                self.entries.append(chunk)

        return self.entries
