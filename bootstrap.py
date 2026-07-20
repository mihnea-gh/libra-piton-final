"""
Knowledge base bootstrap.

Builds and embeds both knowledge base registries (Facts, Procedures) once
at application startup, so the rest of the app can treat "the knowledge
base" as a couple of ready-to-query in-memory objects rather than raw
files on disk.
"""

import logging

from embeddings_client import EmbeddingsClient
from knowledge.registry import FactsRegistry, ProceduresRegistry
from observability import PerformanceMetrics

logger = logging.getLogger(__name__)


def build_knowledge_base(metrics=None):
    """Load and embed the Facts and Procedures registries.

    Returns (facts_registry, procedures_registry, embeddings_client) - the
    same embeddings_client used to embed the knowledge base is handed back
    so callers (e.g. a Retriever) can reuse it to embed user questions with
    the exact same model.
    """
    metrics = metrics or PerformanceMetrics()
    embeddings_client = EmbeddingsClient()

    with metrics.measure("knowledge_base_build"):
        facts_registry = FactsRegistry()
        facts_registry.load()
        facts_registry.build_embeddings(embeddings_client)

        procedures_registry = ProceduresRegistry()
        procedures_registry.load()
        procedures_registry.build_embeddings(embeddings_client)

        # Flush once, after both registries are embedded, rather than after
        # every single vector - one file write instead of ~30.
        embeddings_client.cache.save()

    cache_stats = embeddings_client.cache.get_summary()
    logger.info(
        "knowledge base built: %d facts, %d procedure chunks",
        len(facts_registry.all_entries()),
        len(procedures_registry.all_entries()),
        extra={
            "event": "knowledge_base_built",
            "fact_count": len(facts_registry.all_entries()),
            "procedure_chunk_count": len(procedures_registry.all_entries()),
            "cache_hits": cache_stats["hits"],
            "cache_misses": cache_stats["misses"],
        },
    )

    return facts_registry, procedures_registry, embeddings_client
