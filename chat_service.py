"""
Chat service: the application, minus any user interface.

Everything the CLI does that isn't printing or reading input lives here -
building the knowledge base, holding the tools, routing a message to an
Agent, and persisting sessions. A front end (the CLI, the web server, or
anything else later) only has to call these methods.

The concurrency model matters here in a way it didn't for the CLI. The
web server handles requests on multiple threads, so two requests could
touch the same conversation at once. Each session therefore owns a lock,
and a session's state is only ever mutated while holding it.
"""

import logging
import threading

from agent import Agent
from bootstrap import build_knowledge_base
from conversation_context import ConversationContext
from llm_client import LLMClient
from observability import PerformanceMetrics
from retriever import Retriever
from session_store import Session, SessionError, SessionStore
from token_tracker import TokenUsageTracker
from tools.registry import discover_tools

logger = logging.getLogger(__name__)


class ConversationState:
    """One live conversation: its context, its usage counters, its lock."""

    def __init__(self, session):
        self.session = session
        self.context = ConversationContext()
        self.context.load_messages(session.messages)
        self.token_tracker = TokenUsageTracker()
        self.token_tracker.restore(session.usage)
        self.lock = threading.Lock()


class ChatService:
    """Builds the agent stack once and serves any number of conversations.

    The expensive parts - the embedded knowledge base, the retriever, the
    discovered tools - are built a single time and shared by every
    conversation. Only the per-conversation state (message history, token
    counters) is duplicated, which is what makes serving many sessions
    cheap.
    """

    def __init__(self):
        self.metrics = PerformanceMetrics()

        self.facts_registry, self.procedures_registry, self.embeddings_client = (
            build_knowledge_base(self.metrics)
        )
        self.retriever = Retriever(
            self.embeddings_client, self.facts_registry, self.procedures_registry
        )
        self.tools = discover_tools(services={"retriever": self.retriever})
        self.llm_client = LLMClient()
        self.store = SessionStore()

        self._states = {}
        # Guards the _states dict itself (which sessions exist), as opposed
        # to each session's own lock, which guards that conversation's
        # messages. Two locks because they protect two different things:
        # one request may create a session while another sends a message to
        # a different one, and those shouldn't block each other.
        self._states_lock = threading.Lock()

    # --- session lifecycle -------------------------------------------------

    def _get_state(self, session_id):
        """Return the live state for a session, loading it from disk if needed."""
        with self._states_lock:
            state = self._states.get(session_id)
            if state is not None:
                return state

            session = self.store.load(session_id)  # raises SessionError if absent
            state = ConversationState(session)
            self._states[session_id] = state
            return state

    def create_session(self):
        session = self.store.create()
        self.store.save(session)
        with self._states_lock:
            self._states[session.id] = ConversationState(session)
        return self.describe_session(session.id)

    def delete_session(self, session_id):
        self.store.delete(session_id)
        with self._states_lock:
            self._states.pop(session_id, None)

    def list_sessions(self):
        return self.store.list_sessions()

    def describe_session(self, session_id):
        """Full detail for one session, including its messages.

        Tool-call plumbing (tool results, and assistant messages that only
        request a tool) is filtered out: it's essential to the model but
        noise in a chat window, which should show what was actually said.
        """
        state = self._get_state(session_id)
        with state.lock:
            visible = [
                {"role": m["role"], "content": m.get("content") or ""}
                for m in state.context.get_conversation_messages()
                if m["role"] in ("user", "assistant") and m.get("content")
            ]
            return {
                "id": state.session.id,
                "title": state.session.derive_title(),
                "created_at": state.session.created_at,
                "updated_at": state.session.updated_at,
                "messages": visible,
                "usage": state.token_tracker.get_summary(),
            }

    def export_session(self, session_id):
        """The complete session as a portable dict.

        Deliberately the raw stored shape - including tool messages, which
        describe_session hides - because an export is meant to be
        re-importable, and a chat that lost its tool calls wouldn't replay
        the same way.
        """
        state = self._get_state(session_id)
        with state.lock:
            state.session.messages = state.context.get_conversation_messages()
            state.session.usage = state.token_tracker.get_summary()
            return state.session.to_dict()

    def import_session(self, data):
        """Create a new session from exported data.

        Reuses Session.from_dict for validation and always mints a fresh
        id, exactly like the CLI's /import - an import must never overwrite
        an existing conversation.
        """
        session = Session.from_dict(data, session_id=self.store.create().id)
        self.store.save(session)
        with self._states_lock:
            self._states[session.id] = ConversationState(session)
        return self.describe_session(session.id)

    # --- conversation ------------------------------------------------------

    def send_message(self, session_id, message):
        """Process one user message and return the reply plus updated usage."""
        if not message or not message.strip():
            raise ValueError("Message cannot be empty.")

        state = self._get_state(session_id)

        # Held for the whole turn: a conversation is a sequence, and two
        # messages interleaving inside one history would corrupt it (the
        # API requires tool results to directly follow their request).
        with state.lock:
            agent = Agent(
                self.llm_client,
                state.context,
                tools=self.tools,
                retriever=self.retriever,
                token_tracker=state.token_tracker,
                metrics=self.metrics,
            )
            reply = agent.process_message(message)

            state.session.messages = state.context.get_conversation_messages()
            state.session.usage = state.token_tracker.get_summary()
            try:
                self.store.save(state.session)
            except SessionError as exc:
                # A failed save must not lose the reply the user just paid
                # for - log it and return the answer anyway.
                logger.error("Could not persist session: %s", exc)

            return {
                "reply": reply,
                "session_id": state.session.id,
                "title": state.session.derive_title(),
                "usage": state.token_tracker.get_summary(),
            }

    # --- introspection -----------------------------------------------------

    def stats(self):
        return {
            "performance": self.metrics.get_summary(),
            "embedding_cache": self.embeddings_client.cache.get_summary(),
            "knowledge_base": {
                "facts": len(self.facts_registry.all_entries()),
                "procedure_chunks": len(self.procedures_registry.all_entries()),
            },
            "tools": [tool.name for tool in self.tools],
        }

    def shutdown(self):
        """Flush anything held in memory. Safe to call more than once."""
        self.embeddings_client.cache.save()
