"""
LLM integration layer.

This module is responsible for all communication
with the language model (Groq's OpenAI-compatible chat completions API).
"""

import requests

from config import GROQ_API_KEY, GROQ_MODEL_NAME, GROQ_CHAT_ENDPOINT
from errors import LLMUnavailableError
from tools.tool import Tool

REQUEST_TIMEOUT_SECONDS = 30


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

        if response.status_code == 401:
            raise LLMUnavailableError(
                "Groq API rejected the request: invalid or missing API key."
            )
        if response.status_code == 429:
            raise LLMUnavailableError("Groq API rate limit exceeded.")
        if response.status_code >= 500:
            raise LLMUnavailableError(
                f"Groq API server error (status {response.status_code})."
            )

        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            raise LLMUnavailableError(f"Groq API request failed: {exc}") from exc

        return response.json()
