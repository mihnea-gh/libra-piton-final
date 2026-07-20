"""
Knowledge base bootstrap.

Builds and embeds both knowledge base registries (Facts, Procedures) once
at application startup, so the rest of the app can treat "the knowledge
base" as a couple of ready-to-query in-memory objects rather than raw
files on disk.
"""

from embeddings_client import EmbeddingsClient
from knowledge.registry import FactsRegistry, ProceduresRegistry


def build_knowledge_base():
    """Load and embed the Facts and Procedures registries.

    Returns (facts_registry, procedures_registry, embeddings_client) - the
    same embeddings_client used to embed the knowledge base is handed back
    so callers (e.g. a Retriever) can reuse it to embed user questions with
    the exact same model.
    """
    embeddings_client = EmbeddingsClient()

    facts_registry = FactsRegistry()
    facts_registry.load()
    facts_registry.build_embeddings(embeddings_client)

    procedures_registry = ProceduresRegistry()
    procedures_registry.load()
    procedures_registry.build_embeddings(embeddings_client)

    return facts_registry, procedures_registry, embeddings_client
