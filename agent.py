"""Core agent orchestration.
The agent coordinates communication between
the conversation context and the language model."""

import json
import logging

from config import FALLBACK_LLM_ERROR
from errors import LLMUnavailableError
from token_tracker import TokenUsageTracker

logger = logging.getLogger(__name__)


class Agent:
    """Orchestrates one conversation turn: retrieval, the LLM call(s),
    tool execution, and token tracking, all in terms of the injected
    llm_client/context/tools/retriever/token_tracker collaborators."""

    def __init__(self, llm_client, context, tools=None, retriever=None, token_tracker=None):
        self.llm_client = llm_client
        self.context = context
        self.tools = {tool.name: tool for tool in tools} if tools else {}
        self.retriever = retriever
        self.token_tracker = token_tracker or TokenUsageTracker()

    def _handle_tool_calls(self, tool_calls):
        results = []
        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            # Groq (OpenAI-compatible) returns arguments as a JSON string,
            # not a dict, so it must be parsed before being unpacked.
            arguments = json.loads(tc["function"]["arguments"])
            tool_id = tc["id"]

            tool = self.tools.get(tool_name)
            if tool:
                try:
                    result = tool.callback(**arguments)
                except Exception as exc:
                    # A single misbehaving tool shouldn't be able to crash
                    # the whole conversation - report the failure back to
                    # the model as a tool result, same as any other answer.
                    logger.error("Tool '%s' raised an error: %s", tool_name, exc)
                    result = f"Tool '{tool_name}' failed: {exc}"
            else:
                result = f"Tool '{tool_name}' not found"

            results.append({
                "role": "tool",
                "tool_call_id": tool_id,
                "content": str(result)
            })
        return results

    def process_message(self, user_message):
        if self.retriever:
            retrieved_entries = self.retriever.search(user_message)
            self.context.refresh_system_prompt(retrieved_entries)

        self.context.add_message({
            "role": "user",
            "content": user_message
        })

        try:
            response = self.llm_client.generate_response(
                self.context.get_history(),
                tools=list(self.tools.values())
            )
        except LLMUnavailableError as exc:
            logger.error("LLM call failed: %s", exc)
            self.context.add_message({"role": "assistant", "content": FALLBACK_LLM_ERROR})
            return FALLBACK_LLM_ERROR

        self.token_tracker.record(response.get("usage"))

        message = response["choices"][0]["message"]
        tool_calls = message.get("tool_calls", [])

        if tool_calls:
            self.context.add_message(message)

            tool_results = self._handle_tool_calls(tool_calls)
            for result in tool_results:
                self.context.add_message(result)

            try:
                response = self.llm_client.generate_response(
                    self.context.get_history()
                )
            except LLMUnavailableError as exc:
                logger.error("LLM follow-up call failed: %s", exc)
                self.context.add_message({"role": "assistant", "content": FALLBACK_LLM_ERROR})
                return FALLBACK_LLM_ERROR

            self.token_tracker.record(response.get("usage"))
            message = response["choices"][0]["message"]

        self.context.add_message(message)
        return message.get("content", "")
