"""
Conversation memory management.

This module is responsible for storing and retrieving
messages exchanged between the user and the AI assistant.
"""
import json

from config import CONTEXT_TOKEN_LIMIT
from knowledge.prompt_loader import load_persona

# Rough rule of thumb for English text - good enough to decide "are we
# getting close to the budget?" without needing an exact tokenizer. The
# real prompt_tokens count is only known *after* calling the API (see
# TokenUsageTracker), but trimming has to happen *before* that call, so an
# estimate is unavoidable here regardless of how precise the tokenizer is
# elsewhere.
CHARS_PER_TOKEN = 4


class ConversationContext:
    def __init__(self):
        self.persona = load_persona()
        self.messages = [
            self.assemble_system_prompt(retrieved_entries=None)
        ]

    def assemble_system_prompt(self, retrieved_entries=None):
        """Build the system message from the persona plus retrieved knowledge.

        `retrieved_entries` distinguishes three states:
        - None: retrieval hasn't run yet (only true for the very first
          system message, before the user has asked anything) - persona
          only, nothing to say about a search that never happened.
        - [] (empty list): retrieval *did* run but found nothing relevant
          enough (or the embeddings service was unavailable - Retriever
          treats that the same way). This is the fallback case: rather
          than staying silent and risking a fabricated "sourced" answer,
          an explicit note tells the model to say it doesn't have a
          specific recipe/fact for this and to answer from general
          knowledge instead.
        - non-empty list: inject the retrieved text as extra context.
        """
        content = self.persona

        if retrieved_entries:
            knowledge_lines = "\n".join(
                f"- {entry['text']}" for entry in retrieved_entries
            )
            content += (
                "\n\n## Relevant knowledge for this question\n"
                "Use the following if it helps answer the user's current "
                f"message:\n{knowledge_lines}"
            )
        elif retrieved_entries is not None:
            content += (
                "\n\n## Relevant knowledge for this question\n"
                "No matching recipe or fact was found in the knowledge base "
                "for this question. Answer from general culinary knowledge, "
                "and be clear that this isn't coming from a specific stored "
                "recipe or fact."
            )

        return {
            "role": "system",
            "content": content
        }

    def refresh_system_prompt(self, retrieved_entries):
        """Replace the system message in place with freshly retrieved context.

        The retrieved knowledge is never appended as a turn in the
        conversation - only the current system message is replaced. If it
        were appended instead, every turn's retrieved chunks would pile up
        forever, repeating old context and inflating token cost turn after
        turn.
        """
        self.messages[0] = self.assemble_system_prompt(retrieved_entries)

    def add_message(self, message):
        self.messages.append(message)
        self.trim_if_needed()

    def get_history(self):
        return self.messages

    def get_conversation_messages(self):
        """The conversation without the system prompt.

        This is what gets persisted by SessionStore. The system message is
        excluded on purpose: it's regenerated from the persona file plus
        this turn's retrieval every time, so saving it would mean a
        conversation resumed tomorrow silently carried yesterday's persona
        and yesterday's retrieved chunks.
        """
        return self.messages[1:]

    def load_messages(self, messages):
        """Restore a saved conversation, keeping the current system prompt.

        Index 0 is left untouched (it's the freshly assembled system
        message) and everything after it is replaced, so a restored
        conversation starts with today's persona rather than a stored one.
        """
        self.messages[1:] = list(messages)
        self.trim_if_needed()

    def _estimate_tokens(self, messages):
        """Approximate how many tokens the history would cost to send.

        Counts tool calls as well as text. An assistant message that only
        requests a tool has `content: None` but still carries the tool
        name and a JSON argument string, which are very much sent to the
        API and paid for - measured at roughly 230 characters for a single
        realistic call. Counting only `content` reported those messages as
        free, so a tool-heavy conversation could sit well over
        CONTEXT_TOKEN_LIMIT without trimming ever being triggered, which
        is precisely the situation the limit exists to prevent.
        """
        total_chars = 0
        for message in messages:
            total_chars += len(message.get("content") or "")
            tool_calls = message.get("tool_calls")
            if tool_calls:
                total_chars += len(json.dumps(tool_calls))
        return total_chars // CHARS_PER_TOKEN

    def _group_into_turns(self):
        """Group every non-system message into whole conversation turns.

        A turn starts at a user message and includes everything that
        follows until the next user message: the assistant's tool-call
        request (if any), the tool result(s), and the final assistant
        reply. Grouping this way lets trimming drop or keep a turn as one
        unit, so a tool-calling round is never cut in half.
        """
        turns = []
        for message in self.messages[1:]:
            if message["role"] == "user" or not turns:
                turns.append([message])
            else:
                turns[-1].append(message)
        return turns

    def trim_if_needed(self):
        """Drop the oldest turns while the estimated history size is over budget.

        This is a sliding-window truncation: no summarization, just
        dropping whole turns from the oldest end until back under
        CONTEXT_TOKEN_LIMIT. The system message (index 0) is never
        touched, and the most recent turn is always kept even if it alone
        exceeds the budget - trimming only ever removes *older* context.
        """
        while self._estimate_tokens(self.messages) > CONTEXT_TOKEN_LIMIT:
            turns = self._group_into_turns()
            if len(turns) <= 1:
                break

            oldest_turn_size = len(turns[0])
            del self.messages[1:1 + oldest_turn_size]
