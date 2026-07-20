"""
HTTP backend and REST API.

Built on Python's standard-library `http.server` rather than Flask or
FastAPI, to keep the project's dependency list at exactly one package
(`requests`). For a small local API this is a fair trade: routing and JSON
handling are a few dozen lines, and there is nothing to install.

Endpoints:

    GET    /                      the web UI
    GET    /api/sessions          list saved conversations
    POST   /api/sessions          create a conversation
    GET    /api/sessions/<id>     one conversation, with its messages
    DELETE /api/sessions/<id>     delete a conversation
    POST   /api/sessions/<id>/messages   send a message, get the reply
    GET    /api/stats             performance, cache, and knowledge base info

Bound to 127.0.0.1 by design: this server has no authentication, so it
must not be reachable from the network. See SERVER_HOST in config.py.
"""

import json
import logging
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chat_service import ChatService
from config import SERVER_HOST, SERVER_PORT
from session_store import SessionError

logger = logging.getLogger(__name__)

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
# Requests larger than this are refused unread. Without a ceiling, a
# client could announce a huge body and exhaust the server's memory.
MAX_REQUEST_BYTES = 256 * 1024

_SESSION_PATH = re.compile(r"^/api/sessions/(?P<id>[A-Za-z0-9_-]+)$")
_MESSAGES_PATH = re.compile(r"^/api/sessions/(?P<id>[A-Za-z0-9_-]+)/messages$")
_EXPORT_PATH = re.compile(r"^/api/sessions/(?P<id>[A-Za-z0-9_-]+)/export$")


class ChatRequestHandler(BaseHTTPRequestHandler):
    """Routes HTTP requests to the shared ChatService.

    The service is a class attribute set once at startup, so every request
    thread reaches the same knowledge base and session state rather than
    rebuilding it per request.
    """

    service = None
    server_version = "ChefBasil/1.0"

    # --- response helpers --------------------------------------------------

    def _send(self, status, body, content_type="application/json"):
        payload = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        # Nothing this server returns should ever be cached: API responses
        # are live state, and caching the UI means editing index.html has no
        # visible effect until the user knows to force-reload - which cost
        # exactly one confused "where is the button?" already.
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            # The browser navigated away mid-response. Normal, not an error.
            logger.debug("Client disconnected before the response was sent.")

    def _send_json(self, status, data):
        self._send(status, json.dumps(data, ensure_ascii=False))

    def _send_error_json(self, status, message):
        self._send_json(status, {"error": message})

    def _read_json_body(self):
        """Parse the request body as JSON, raising ValueError on anything odd."""
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise ValueError("Invalid Content-Length header.")

        if length <= 0:
            raise ValueError("Request body is empty.")
        if length > MAX_REQUEST_BYTES:
            raise ValueError("Request body is too large.")

        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Request body is not valid JSON: {exc}")

    def log_message(self, fmt, *args):
        """Route access logs through `logging` instead of writing to stderr.

        The default implementation prints straight to stderr, bypassing the
        structured JSON log entirely.

        Overrides BaseHTTPRequestHandler.log_message, which names the first
        parameter `format`; renamed here because that shadows the builtin,
        and http.server only ever passes it positionally. The format string
        is intentionally unused - the request line is rebuilt from
        self.command and self.path so the fields land in the JSON log
        separately rather than pre-formatted into one string.
        """
        logger.info(
            "%s %s",
            self.command,
            self.path,
            extra={"event": "http_request", "method": self.command, "path": self.path},
        )

    # --- routing -----------------------------------------------------------

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._serve_ui()
        if self.path == "/api/sessions":
            return self._send_json(200, {"sessions": self.service.list_sessions()})
        if self.path == "/api/stats":
            return self._send_json(200, self.service.stats())

        match = _EXPORT_PATH.match(self.path)
        if match:
            return self._handle(lambda: self.service.export_session(match.group("id")))

        match = _SESSION_PATH.match(self.path)
        if match:
            return self._handle(lambda: self.service.describe_session(match.group("id")))

        self._send_error_json(404, f"No such endpoint: {self.path}")

    def do_POST(self):
        if self.path == "/api/sessions":
            return self._handle(self.service.create_session, status=201)

        if self.path == "/api/sessions/import":
            return self._handle_import()

        match = _MESSAGES_PATH.match(self.path)
        if match:
            return self._handle_message(match.group("id"))

        self._send_error_json(404, f"No such endpoint: {self.path}")

    def do_DELETE(self):
        match = _SESSION_PATH.match(self.path)
        if match:
            return self._handle(
                lambda: (self.service.delete_session(match.group("id")), {"deleted": True})[1]
            )

        self._send_error_json(404, f"No such endpoint: {self.path}")

    # --- handlers ----------------------------------------------------------

    def _serve_ui(self):
        path = os.path.join(WEB_DIR, "index.html")
        try:
            with open(path, "rb") as f:
                self._send(200, f.read(), content_type="text/html; charset=utf-8")
        except OSError as exc:
            logger.error("Could not read the UI file %s: %s", path, exc)
            self._send_error_json(500, "The web interface files are missing.")

    def _handle(self, action, status=200):
        """Run an action, mapping known failures onto HTTP status codes.

        Every handler funnels through here so error semantics are defined
        in one place: a missing session is always a 404, bad input is
        always a 400, and anything unforeseen is a 500 with the detail in
        the log rather than in the response.
        """
        try:
            return self._send_json(status, action())
        except SessionError as exc:
            self._send_error_json(404, str(exc))
        except ValueError as exc:
            self._send_error_json(400, str(exc))
        except Exception as exc:
            # Deliberately generic to the client: internal failure details
            # belong in the log, not in an HTTP response.
            logger.exception("Unhandled error serving %s", self.path)
            self._send_error_json(500, "Internal server error.")

    def _handle_import(self):
        try:
            body = self._read_json_body()
        except ValueError as exc:
            return self._send_error_json(400, str(exc))

        # Session.from_dict raises SessionError on a malformed file, which
        # _handle maps to 404 - wrong for bad *input*, so it's converted to
        # the ValueError that _handle maps to 400.
        def do_import():
            try:
                return self.service.import_session(body)
            except SessionError as exc:
                raise ValueError(str(exc)) from exc

        self._handle(do_import, status=201)

    def _handle_message(self, session_id):
        try:
            body = self._read_json_body()
        except ValueError as exc:
            return self._send_error_json(400, str(exc))

        message = body.get("message")
        if not isinstance(message, str):
            return self._send_error_json(400, "Field 'message' must be a string.")

        self._handle(lambda: self.service.send_message(session_id, message))


def run_server(host=SERVER_HOST, port=SERVER_PORT):
    """Build the service once, then serve until interrupted."""
    print("Loading knowledge base...")
    service = ChatService()
    print(
        f"Knowledge base ready. Tools: {', '.join(t.name for t in service.tools)}"
    )

    ChatRequestHandler.service = service

    # ThreadingHTTPServer so a slow turn (an LLM call takes seconds) doesn't
    # block every other request - including the browser loading the page.
    httpd = ThreadingHTTPServer((host, port), ChatRequestHandler)
    print(f"\nChef Basil is serving at http://{host}:{port}  (Ctrl-C to stop)")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        httpd.server_close()
        service.shutdown()
