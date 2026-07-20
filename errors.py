"""
Custom exceptions for external service failures.

Centralizing these lets callers anywhere in the app catch "the LLM is
unavailable" or "embeddings are unavailable" as a single, meaningful
exception type, without needing to know or care which underlying
requests/HTTP error caused it.
"""


class LLMUnavailableError(Exception):
    """Raised when the Groq chat API cannot be reached or returns an error."""


class EmbeddingsUnavailableError(Exception):
    """Raised when the local Ollama embeddings endpoint cannot be reached or returns an error."""
