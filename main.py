"""
Application entry point.

Provides a command-line interface for interacting with the agent, plus
slash commands for managing saved sessions.

Commands are dispatched through a dict of {name: handler} rather than an
if/elif chain, so adding one means adding one entry - and `/help` is
generated from that same dict, which means it can never drift out of date.
"""

import json
import sys

from chat_service import ChatService
from config import check_api_key
from observability import setup_logging
from session_store import SessionError


class ChatCLI:
    """The terminal front end: input, output, and the slash commands.

    Holds no agent, retriever or knowledge base of its own - all of that
    lives in ChatService, exactly as it does for the web server. This class
    is only responsible for reading lines and printing them, which is what
    keeps the two front ends from drifting apart: a change to how a turn is
    processed happens once, in the service, and both get it.
    """

    def __init__(self, service):
        self.service = service
        self.session_id = service.create_session()["id"]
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

    def switch_to(self, session_id):
        """Point the CLI at a different conversation.

        No state is restored here - the service already holds every live
        conversation, so switching is only a matter of which id subsequent
        messages are sent to.
        """
        described = self.service.describe_session(session_id)
        self.session_id = described["id"]
        print(
            f"Switched to session '{described['title']}' "
            f"({described['id']}, {len(described['messages'])} messages)."
        )

    # --- command handlers --------------------------------------------------

    def cmd_help(self, _arg):
        print("\nCommands:")
        for name, (_handler, description) in self.commands.items():
            print(f"  {name:<10} {description}")
        print("  anything else is sent to Chef Basil.")

    def cmd_stats(self, _arg):
        print(self.service.metrics.format_summary())

    def cmd_tokens(self, _arg):
        print(format_usage(self.service.describe_session(self.session_id)["usage"]))

    def cmd_sessions(self, _arg):
        summaries = self.service.list_sessions()
        if not summaries:
            print("No saved sessions yet.")
            return

        print(f"\n{'id':<20}{'msgs':>6}  title")
        print("-" * 60)
        for s in summaries:
            marker = "*" if s["id"] == self.session_id else " "
            print(f"{marker}{s['id']:<19}{s['message_count']:>6}  {s['title']}")

    def cmd_new(self, _arg):
        self.switch_to(self.service.create_session()["id"])

    def cmd_open(self, arg):
        if not arg:
            print("Usage: /open <session-id>   (see /sessions)")
            return
        self.switch_to(arg)

    def cmd_delete(self, arg):
        if not arg:
            print("Usage: /delete <session-id>")
            return
        if arg == self.session_id:
            print("Cannot delete the session you're currently in - /new first.")
            return
        self.service.delete_session(arg)
        print(f"Deleted session {arg}.")

    def cmd_export(self, arg):
        if not arg:
            print("Usage: /export <path.json>")
            return

        data = self.service.export_session(self.session_id)
        try:
            with open(arg, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except OSError as exc:
            raise SessionError(f"Could not export to {arg}: {exc}") from exc
        print(f"Exported {len(data['messages'])} messages to {arg}.")

    def cmd_import(self, arg):
        if not arg:
            print("Usage: /import <path.json>")
            return

        try:
            with open(arg, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise SessionError(f"Could not read {arg}: {exc}") from exc

        imported = self.service.import_session(data)
        print(f"Imported as new session {imported['id']}.")
        self.switch_to(imported["id"])

    def cmd_exit(self, _arg):
        self.running = False

    # --- main loop ---------------------------------------------------------

    def handle(self, user_input):
        """Route one line of input to a command handler or to the agent.

        Every command's failures are caught here rather than inside each
        handler, so a missing session or an unreadable file prints one
        readable line instead of a traceback - the terminal equivalent of
        the web server's single error-mapping point.
        """
        command, _, argument = user_input.partition(" ")
        handler = self.commands.get(command.lower())

        if handler:
            try:
                handler[0](argument.strip())
            except (SessionError, ValueError) as exc:
                print(f"[error] {exc}")
            return

        if user_input.startswith("/"):
            # A mistyped command is answered here rather than forwarded to
            # the model, which would spend tokens and several seconds only
            # to reply that it doesn't know what "/staats" means. Matches
            # what the web UI does with the same input.
            print(f"[error] Unknown command '{command}'. Type /help for the list.")
            return

        result = self.service.send_message(self.session_id, user_input)
        print(f"\nAI: {result['reply']}")
        print(format_usage(result["usage"]))

    def run(self):
        while self.running:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                # Ctrl-C / Ctrl-D should end the session the same way /exit
                # does - saved, not lost. The service already persists after
                # every turn, so nothing is in flight at this point.
                print()
                break

            if not user_input:
                continue

            self.handle(user_input)

        self.service.shutdown()
        print("\n" + self.service.metrics.format_summary())
        print(f"\nSession saved as {self.session_id}. Goodbye!")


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

    print("Loading knowledge base...")
    service = ChatService()

    cache_stats = service.embeddings_client.cache.get_summary()
    knowledge = service.stats()["knowledge_base"]
    print(
        f"Knowledge base ready: {knowledge['facts']} facts, "
        f"{knowledge['procedure_chunks']} procedure chunks embedded "
        f"({cache_stats['hits']} from cache, {cache_stats['misses']} newly computed)."
    )
    print(f"Tools loaded: {', '.join(tool.name for tool in service.tools)}")

    cli = ChatCLI(service)
    print("AI Assistant started. Type /help for commands, /exit to quit.")
    cli.run()


if __name__ == "__main__":
    main()
