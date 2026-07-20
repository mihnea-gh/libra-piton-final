"""
Application entry point.

Provides a command-line interface for interacting with the agent, plus
slash commands for managing saved sessions.

Commands are dispatched through a dict of {name: handler} rather than an
if/elif chain, so adding one means adding one entry - and `/help` is
generated from that same dict, which means it can never drift out of date.
"""

import sys

from agent import Agent
from bootstrap import build_knowledge_base
from config import check_api_key
from conversation_context import ConversationContext
from llm_client import LLMClient
from observability import PerformanceMetrics, setup_logging
from retriever import Retriever
from session_store import SessionError, SessionStore
from tools.registry import discover_tools


class ChatCLI:
    """Holds everything one interactive run needs, and the command handlers.

    Keeping this as an object (rather than module-level globals) is what
    makes switching sessions possible: `/open` swaps out self.session and
    self.context while the agent, retriever, and knowledge base - the
    expensive things - stay exactly as they are.
    """

    def __init__(self, agent, context, store, session, embeddings_client, metrics):
        self.agent = agent
        self.context = context
        self.store = store
        self.session = session
        self.embeddings_client = embeddings_client
        self.metrics = metrics
        self.running = True

        self.commands = {
            "/help": (self.cmd_help, "show this help"),
            "/stats": (self.cmd_stats, "per-stage performance timings"),
            "/tokens": (self.cmd_tokens, "token usage and estimated cost"),
            "/sessions": (self.cmd_sessions, "list saved conversations"),
            "/new": (self.cmd_new, "start a new conversation"),
            "/open": (self.cmd_open, "<id> resume a saved conversation"),
            "/delete": (self.cmd_delete, "<id> delete a saved conversation"),
            "/export": (self.cmd_export, "<path> write this conversation to a file"),
            "/import": (self.cmd_import, "<path> load a conversation from a file"),
            "/exit": (self.cmd_exit, "save and quit"),
        }

    # --- session helpers ---------------------------------------------------

    def persist(self):
        """Snapshot the live conversation into the session file.

        Called after every turn rather than only on exit, so a crash (or a
        closed terminal) costs at most the turn in progress.
        """
        self.session.messages = self.context.get_conversation_messages()
        self.session.usage = self.agent.token_tracker.get_summary()
        try:
            self.store.save(self.session)
        except SessionError as exc:
            # Losing persistence is bad; losing the conversation you are
            # currently having because saving failed is worse.
            print(f"[warning] could not save session: {exc}")

    def switch_to(self, session):
        """Point the CLI at a different session, restoring its state."""
        self.session = session
        self.context.load_messages(session.messages)
        self.agent.token_tracker.restore(session.usage)
        print(
            f"Switched to session '{session.derive_title()}' "
            f"({session.id}, {len(session.messages)} messages)."
        )

    # --- command handlers --------------------------------------------------

    def cmd_help(self, _arg):
        print("\nCommands:")
        for name, (_handler, description) in self.commands.items():
            print(f"  {name:<10} {description}")
        print("  anything else is sent to Chef Basil.")

    def cmd_stats(self, _arg):
        print(self.metrics.format_summary())

    def cmd_tokens(self, _arg):
        print(format_usage(self.agent.token_tracker.get_summary()))

    def cmd_sessions(self, _arg):
        summaries = self.store.list_sessions()
        if not summaries:
            print("No saved sessions yet.")
            return

        print(f"\n{'id':<20}{'msgs':>6}  title")
        print("-" * 60)
        for s in summaries:
            marker = "*" if s["id"] == self.session.id else " "
            print(f"{marker}{s['id']:<19}{s['message_count']:>6}  {s['title']}")

    def cmd_new(self, _arg):
        self.persist()
        self.switch_to(self.store.create())

    def cmd_open(self, arg):
        if not arg:
            print("Usage: /open <session-id>   (see /sessions)")
            return
        try:
            session = self.store.load(arg)
        except SessionError as exc:
            print(f"[error] {exc}")
            return

        self.persist()
        self.switch_to(session)

    def cmd_delete(self, arg):
        if not arg:
            print("Usage: /delete <session-id>")
            return
        if arg == self.session.id:
            print("Cannot delete the session you're currently in - /new first.")
            return
        try:
            self.store.delete(arg)
        except SessionError as exc:
            print(f"[error] {exc}")
            return
        print(f"Deleted session {arg}.")

    def cmd_export(self, arg):
        if not arg:
            print("Usage: /export <path.json>")
            return
        self.persist()
        try:
            path = self.store.export(self.session, arg)
        except SessionError as exc:
            print(f"[error] {exc}")
            return
        print(f"Exported {len(self.session.messages)} messages to {path}.")

    def cmd_import(self, arg):
        if not arg:
            print("Usage: /import <path.json>")
            return
        try:
            session = self.store.import_from(arg)
        except SessionError as exc:
            print(f"[error] {exc}")
            return

        self.persist()
        print(f"Imported as new session {session.id}.")
        self.switch_to(session)

    def cmd_exit(self, _arg):
        self.running = False

    # --- main loop ---------------------------------------------------------

    def handle(self, user_input):
        """Route one line of input to a command handler or to the agent."""
        command, _, argument = user_input.partition(" ")
        handler = self.commands.get(command.lower())

        if handler:
            handler[0](argument.strip())
            return

        response = self.agent.process_message(user_input)
        print(f"\nAI: {response}")
        print(format_usage(self.agent.token_tracker.get_summary()))
        self.persist()

    def run(self):
        while self.running:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                # Ctrl-C / Ctrl-D should end the session the same way /exit
                # does - saved, not lost.
                print()
                break

            if not user_input:
                continue

            self.handle(user_input)

        self.persist()
        self.embeddings_client.cache.save()
        print("\n" + self.metrics.format_summary())
        print(f"\nSession saved as {self.session.id}. Goodbye!")


def format_usage(summary):
    cost = summary["estimated_cost_usd"]
    cost_str = f"${cost:.4f}" if cost is not None else "n/a"
    return (
        f"[session tokens - prompt: {summary['prompt_tokens']}, "
        f"completion: {summary['completion_tokens']}, "
        f"total: {summary['total_tokens']} | est. cost: {cost_str}]"
    )


def configure_console_encoding():
    """Make stdout able to print anything the model might say.

    Windows consoles default to a legacy 8-bit codepage (cp1252 here), and
    printing a character it can't represent - an emoji, a CJK character -
    raises UnicodeEncodeError and kills the turn. Since the model's output
    is arbitrary text from a language model, that is a real, reachable
    crash, not a theoretical one.

    Switching to UTF-8 fixes it on capable terminals; errors="replace" is
    the safety net for the ones where it isn't, turning an unprintable
    character into a placeholder instead of an exception.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            # Non-standard streams (a pipe wrapper, a test double) may not
            # support reconfiguring; printing is best-effort from here.
            pass


def main():
    configure_console_encoding()

    if not check_api_key():
        return

    # First thing in the program: nothing logged before this point would go
    # anywhere useful.
    setup_logging()

    # One metrics collector is shared by bootstrap and the agent, so startup
    # and per-turn timings end up in a single session-wide report.
    metrics = PerformanceMetrics()

    print("Loading knowledge base...")
    facts_registry, procedures_registry, embeddings_client = build_knowledge_base(metrics)
    cache_stats = embeddings_client.cache.get_summary()
    print(
        f"Knowledge base ready: {len(facts_registry.all_entries())} facts, "
        f"{len(procedures_registry.all_entries())} procedure chunks embedded "
        f"({cache_stats['hits']} from cache, {cache_stats['misses']} newly computed)."
    )

    retriever = Retriever(embeddings_client, facts_registry, procedures_registry)

    # `services` is the dependency-injection seam for tools: a tool factory
    # takes whatever it needs from here. Adding a tool that depends on
    # something new means adding one key, not rewiring the discovery layer.
    tools = discover_tools(services={"retriever": retriever})
    print(f"Tools loaded: {', '.join(tool.name for tool in tools)}")

    context = ConversationContext()
    agent = Agent(
        LLMClient(), context, tools=tools, retriever=retriever, metrics=metrics
    )

    store = SessionStore()
    session = store.create()

    cli = ChatCLI(agent, context, store, session, embeddings_client, metrics)
    print("AI Assistant started. Type /help for commands, /exit to quit.")
    cli.run()


if __name__ == "__main__":
    main()
