"""
Session persistence.

A *session* is one saved conversation: its messages, when it started, and
the token/cost totals accumulated during it. Sessions live as individual
JSON files under `sessions/`, one file per conversation, which keeps them
trivially inspectable, backup-able, and deletable by hand - no database,
no schema migration, no extra dependency.

What is deliberately NOT persisted: the system prompt. It is rebuilt from
the persona file plus per-turn retrieval every time (see
ConversationContext), so storing it would mean a conversation resumed
tomorrow would silently keep yesterday's persona and yesterday's retrieved
chunks. Persisting only what can't be regenerated is what keeps the two
concerns from drifting apart.
"""

import json
import logging
import os
import re
from datetime import datetime, timezone

from config import SESSIONS_DIR

logger = logging.getLogger(__name__)

SESSION_FILE_SUFFIX = ".json"
MAX_TITLE_LENGTH = 60
# A session id becomes a filename, so it must not contain path separators,
# "..", or anything else that could escape SESSIONS_DIR.
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _now_iso():
    """UTC timestamp. Sessions may outlive a timezone change or be shared."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SessionError(Exception):
    """Raised when a session cannot be read, written, or is malformed."""


class Session:
    """One conversation: identity, messages, and accumulated usage.

    `messages` holds only the conversation itself (user / assistant / tool
    messages) - never the system prompt, which is regenerated on load.
    """

    def __init__(self, session_id, title="", messages=None, usage=None,
                 created_at=None, updated_at=None):
        self.id = session_id
        self.title = title
        self.messages = messages or []
        self.usage = usage or {}
        self.created_at = created_at or _now_iso()
        self.updated_at = updated_at or self.created_at

    def to_dict(self):
        return {
            # A version tag costs nothing now and is what makes it possible
            # to read old files after the format changes later.
            "schema_version": 1,
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "usage": self.usage,
            "messages": self.messages,
        }

    @classmethod
    def from_dict(cls, data, session_id=None):
        """Build a Session from parsed JSON, validating the essentials.

        Validation matters most for *imported* files, which come from
        outside the application and cannot be assumed well-formed.
        """
        if not isinstance(data, dict):
            raise SessionError("Session data must be a JSON object.")

        messages = data.get("messages", [])
        if not isinstance(messages, list) or not all(
            isinstance(m, dict) and "role" in m for m in messages
        ):
            raise SessionError(
                "Session 'messages' must be a list of objects, each with a 'role'."
            )

        return cls(
            session_id=session_id or data.get("id") or new_session_id(),
            title=data.get("title", ""),
            messages=messages,
            usage=data.get("usage") or {},
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
        )

    def derive_title(self):
        """Name an untitled session after its first user message.

        Cheap and effective: the opening question is almost always what a
        conversation is 'about', so no LLM call is needed to label it.
        """
        if self.title:
            return self.title

        for message in self.messages:
            if message.get("role") == "user" and message.get("content"):
                text = " ".join(message["content"].split())
                self.title = (
                    text[:MAX_TITLE_LENGTH - 3] + "..."
                    if len(text) > MAX_TITLE_LENGTH
                    else text
                )
                return self.title

        return "(empty conversation)"


def new_session_id():
    """Timestamp-based id: unique per second and sorts chronologically."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


class SessionStore:
    """Reads and writes Session objects as JSON files in a directory."""

    def __init__(self, directory=SESSIONS_DIR):
        self.directory = directory
        # Cache of {filename: (mtime, size, summary)} for list_sessions.
        # Listing has to open and parse every session file just to read a
        # title and a message count, which is the whole file including all
        # its messages - measured at 803 KB and 238 ms for 40 sessions. The
        # web UI refreshes the list after every message, so that cost was
        # being paid constantly. Keyed on modification time and size, so an
        # edited or replaced file is re-read automatically.
        self._summary_cache = {}

    def _path_for(self, session_id):
        if not _SAFE_ID.match(session_id or ""):
            # Without this, an id like "../../config" would let a crafted
            # import or a typo write outside the sessions directory.
            raise SessionError(f"Unsafe session id: {session_id!r}")
        return os.path.join(self.directory, session_id + SESSION_FILE_SUFFIX)

    def create(self, title=""):
        """Make a new, empty session. Not written to disk until saved.

        Ids collide if two sessions are created in the same second, so a
        numeric suffix is appended until the filename is free.
        """
        base = new_session_id()
        session_id = base
        suffix = 1
        while os.path.exists(self._path_for(session_id)):
            session_id = f"{base}-{suffix}"
            suffix += 1

        return Session(session_id, title=title)

    def save(self, session):
        """Persist a session, atomically (see EmbeddingCache.save for why)."""
        session.updated_at = _now_iso()
        session.derive_title()

        os.makedirs(self.directory, exist_ok=True)
        path = self._path_for(session.id)
        temp_path = path + ".tmp"

        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(session.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(temp_path, path)
        except OSError as exc:
            raise SessionError(f"Could not save session to {path}: {exc}") from exc

        logger.info(
            "session saved",
            extra={
                "event": "session_saved",
                "session_id": session.id,
                "message_count": len(session.messages),
            },
        )

    def load(self, session_id):
        path = self._path_for(session_id)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError as exc:
            raise SessionError(f"No session named '{session_id}'.") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise SessionError(f"Could not read session {path}: {exc}") from exc

        session = Session.from_dict(data, session_id=session_id)
        logger.info(
            "session loaded",
            extra={
                "event": "session_loaded",
                "session_id": session.id,
                "message_count": len(session.messages),
            },
        )
        return session

    def list_sessions(self):
        """Summaries of every saved session, newest first.

        Individually tolerant of corrupt files: one unreadable session is
        skipped with a warning rather than making the whole list unusable.
        """
        try:
            filenames = os.listdir(self.directory)
        except OSError:
            # No sessions directory yet simply means no sessions yet.
            return []

        summaries = []
        seen = set()

        for filename in filenames:
            if not filename.endswith(SESSION_FILE_SUFFIX):
                continue
            session_id = filename[: -len(SESSION_FILE_SUFFIX)]
            seen.add(filename)

            path = os.path.join(self.directory, filename)
            try:
                stat = os.stat(path)
                fingerprint = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                # Deleted between listdir and stat - just skip it.
                continue

            cached = self._summary_cache.get(filename)
            if cached and cached[0] == fingerprint:
                summaries.append(cached[1])
                continue

            try:
                session = self.load(session_id)
            except SessionError as exc:
                logger.warning("Skipping unreadable session %s: %s", filename, exc)
                continue

            summary = {
                "id": session.id,
                "title": session.derive_title(),
                "updated_at": session.updated_at,
                "message_count": len(session.messages),
            }
            self._summary_cache[filename] = (fingerprint, summary)
            summaries.append(summary)

        # Drop entries for files that no longer exist, so the cache can't
        # grow without bound as sessions are created and deleted.
        for stale in set(self._summary_cache) - seen:
            del self._summary_cache[stale]

        summaries.sort(key=lambda s: s["updated_at"], reverse=True)
        return summaries

    def delete(self, session_id):
        try:
            os.remove(self._path_for(session_id))
        except FileNotFoundError as exc:
            raise SessionError(f"No session named '{session_id}'.") from exc
        except OSError as exc:
            raise SessionError(f"Could not delete session '{session_id}': {exc}") from exc

    def export(self, session, path):
        """Write a session to an arbitrary path, for sharing or backup.

        Same JSON as the stored file - export and import are symmetric, so
        an exported file can be re-imported anywhere without conversion.
        """
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(session.to_dict(), f, indent=2, ensure_ascii=False)
        except OSError as exc:
            raise SessionError(f"Could not export to {path}: {exc}") from exc
        return path

    def import_from(self, path):
        """Read an exported file in as a *new* session.

        A fresh id is always assigned rather than reusing the one in the
        file: importing must never silently overwrite an existing local
        conversation that happens to share an id.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError as exc:
            raise SessionError(f"No such file: {path}") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise SessionError(f"Could not read {path}: {exc}") from exc

        session = Session.from_dict(data, session_id=self.create().id)
        self.save(session)
        return session
