"""
LLM integration layer.

This module is responsible for all communication
with the language model (Groq's OpenAI-compatible chat completions API).
"""

import logging
import time

import requests

from config import (
    GROQ_API_KEY,
    GROQ_MODEL_NAME,
    GROQ_CHAT_ENDPOINT,
    LLM_MAX_RETRIES,
    LLM_MAX_RETRY_WAIT_SECONDS,
)
from errors import LLMUnavailableError, RateLimitError, ToolCallValidationError
from tools.tool import Tool

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 30

# 429 = rate limited, 5xx = server-side problem. Both are worth retrying
# because both are usually temporary; a 4xx about the request itself is not.
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class LLMClient:
    def _tool_to_dict(self, tool: Tool):
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
        }

    def _raise_bad_request(self, response):
        """Turn a 400 into the most specific error we can.

        The one 400 worth distinguishing is `tool_use_failed`: the model
        generated a tool call that didn't match the schema we sent (a
        string where an integer was declared, say). Groq returns the
        attempted call in `failed_generation`, so that text is carried on
        the exception - the agent can often parse the intended call out of
        it and continue instead of failing the turn.
        """
        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}

        message = error.get("message", response.text[:500])

        if error.get("code") == "tool_use_failed":
            raise ToolCallValidationError(
                f"Groq rejected a generated tool call: {message}",
                failed_generation=error.get("failed_generation", ""),
            )

        raise LLMUnavailableError(f"Groq API rejected the request: {message}")

    @staticmethod
    def _retry_after_seconds(response):
        """Read the provider's own "wait this long" hint, if it gave one.

        Groq sends `retry-after` in seconds on a 429. Trusting the server's
        number beats guessing: it knows when the quota actually resets.
        """
        raw = response.headers.get("retry-after")
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _raise_rate_limited(self, response):
        retry_after = self._retry_after_seconds(response)
        wait = f" Retry in about {retry_after:.0f}s." if retry_after else ""
        raise RateLimitError(
            f"Groq API rate limit exceeded.{wait}", retry_after=retry_after
        )

    def generate_response(self, messages, tools=None):
        payload = {
            "model": GROQ_MODEL_NAME,
            "messages": messages,
        }

        if tools:
            payload["tools"] = [self._tool_to_dict(t) for t in tools]
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        # Rate limits and 5xx errors are usually *transient*, so a short
        # wait and one more attempt often turns a failed turn into a
        # successful one. Retrying is deliberately limited to those two
        # cases: a 400 or a 401 will fail identically no matter how many
        # times it's sent, and retrying them would just waste time.
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                response = requests.post(
                    GROQ_CHAT_ENDPOINT,
                    json=payload,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except requests.exceptions.Timeout as exc:
                raise LLMUnavailableError("Groq API request timed out.") from exc
            except requests.exceptions.ConnectionError as exc:
                raise LLMUnavailableError("Could not connect to the Groq API.") from exc

            if response.status_code not in _RETRYABLE_STATUSES:
                break

            if attempt == LLM_MAX_RETRIES:
                break

            # Exponential backoff (1s, 2s, 4s...) unless the server named a
            # figure, which is always more accurate than a guess. Waiting
            # longer than the ceiling isn't worth blocking the user for.
            wait = self._retry_after_seconds(response) or (2 ** attempt)
            if wait > LLM_MAX_RETRY_WAIT_SECONDS:
                break

            logger.warning(
                "Groq returned %s - retrying in %.1fs (attempt %d/%d)",
                response.status_code,
                wait,
                attempt + 1,
                LLM_MAX_RETRIES,
                extra={
                    "event": "llm_retry",
                    "status": response.status_code,
                    "wait_seconds": wait,
                },
            )
            time.sleep(wait)

        if response.status_code == 401:
            raise LLMUnavailableError(
                "Groq API rejected the request: invalid or missing API key."
            )
        if response.status_code == 400:
            self._raise_bad_request(response)
        if response.status_code == 429:
            self._raise_rate_limited(response)
        if response.status_code >= 500:
            raise LLMUnavailableError(
                f"Groq API server error (status {response.status_code})."
            )

        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            # The status line alone is nearly useless for a 4xx: "400 Bad
            # Request" doesn't say *what* was bad. Groq explains the reason
            # in the response body, so it's included here - without it,
            # debugging a malformed request is guesswork.
            raise LLMUnavailableError(
                f"Groq API request failed: {exc}. Response: {response.text[:500]}"
            ) from exc

        return response.json()
