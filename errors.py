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


class RateLimitError(LLMUnavailableError):
    """Raised when the LLM provider refuses the request for rate limiting.

    Distinct from a generic outage because the user advice is completely
    different: "try again in a moment" is wrong if the quota resets in an
    hour. `retry_after` carries the provider's own estimate in seconds
    (None when it didn't give one), so the message can be specific.
    """

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class ToolCallValidationError(LLMUnavailableError):
    """Raised when the model produced a tool call the API rejected as invalid.

    Groq validates generated tool calls against the schema we sent and
    returns HTTP 400 when they don't match - for example an argument typed
    as a string where the schema declares an integer. The response includes
    a `failed_generation` field holding the call the model was trying to
    make, which is often perfectly recoverable.

    It subclasses LLMUnavailableError so that any caller which doesn't know
    about this specific case still handles it safely as "the LLM call
    failed", rather than letting a new exception type escape uncaught.
    """

    def __init__(self, message, failed_generation=""):
        super().__init__(message)
        self.failed_generation = failed_generation
