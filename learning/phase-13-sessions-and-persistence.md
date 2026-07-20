# Phase 13 — Session Management, Multiple Conversations, Export/Import (5p)

**Goal:** stop throwing the entire conversation away when the program closes.

Covers three checklist items at once, because they're the same underlying
capability: *Session Management (2p)*, *Multiple Conversations per User (2p)*,
*Export / Import Conversation History (1p)*.

**Also fixed:** a real crash where an emoji in the model's reply killed the CLI.

---

## 1. The central design question: what do you actually save?

The naive answer is "the message list." But look at what's in
`ConversationContext.messages`:

```
[0] system   <- persona + THIS TURN's retrieved chunks
[1] user
[2] assistant
...
```

Index 0 is **not** conversation. It's a *derived* value, rebuilt from
`persona.md` plus whatever retrieval found for the current question (Phase 6).
If it were saved and restored, a conversation reopened tomorrow would carry:

- yesterday's persona, even if you edited `persona.md` since
- yesterday's retrieved chunks, which are about a question you already asked

So the rule this phase follows:

> **Persist only what cannot be regenerated.**

Messages can't be regenerated — they're the actual history. The system prompt
can, and therefore must be, on every load. That's implemented as a pair of
narrow methods on `ConversationContext`:

```python
def get_conversation_messages(self):
    return self.messages[1:]      # everything EXCEPT the system prompt

def load_messages(self, messages):
    self.messages[1:] = list(messages)   # index 0 deliberately untouched
```

`self.messages[1:] = ...` is slice assignment: it replaces everything from
index 1 onward in place while leaving index 0 — the freshly assembled system
message for *today's* persona — exactly where it is.

Verified explicitly:

```
system prompt still at index 0: system
persisted msgs exclude system:  True
```

## 2. Token totals are part of the session too

A subtler point. If you resume a conversation that already burned 50,000
tokens and the counter starts at zero, the running cost display is a lie.

```python
def restore(self, summary):
    self.prompt_tokens = summary.get("prompt_tokens", 0)
    self.completion_tokens = summary.get("completion_tokens", 0)
    self.call_count = summary.get("calls", 0)
```

It takes **the exact dict `get_summary()` produces**. Save and restore being
symmetric like that means there's no separate serialization format to keep in
sync — a class of bug avoided by construction rather than by care.

Verified: a session saved with 1,800 tokens reloads reporting 1,800 tokens and
$0.001122.

## 3. Storage format — one JSON file per conversation

[`session_store.py`](../session_store.py). No database, no dependency:

```json
{
  "schema_version": 1,
  "id": "20260720-223449",
  "title": "Remember: I am allergic to dairy. Just acknowledge briefly.",
  "created_at": "2026-07-20T19:34:49+00:00",
  "updated_at": "2026-07-20T19:35:13+00:00",
  "usage": { "calls": 2, "prompt_tokens": 1369, ... },
  "messages": [ ... ]
}
```

Design decisions worth understanding:

**One file per session, not one big file.** Saving after every turn means
rewriting the file; with a single combined file you'd rewrite *every*
conversation on every turn, and one corrupted write would lose all of them.
Per-file also means `rm sessions/20260720-223449.json` is a valid way to
delete a conversation.

**`schema_version: 1`.** Costs nothing today. The day you add a field or
change a shape, it's the difference between "read old files with a branch" and
"old files are unreadable."

**UTC timestamps** (`datetime.now(timezone.utc)`). Sessions can outlive a
timezone change or be shared with someone in another one. Local time in
persisted data is a bug waiting for a plane trip.

**Timestamp ids** (`20260720-223449`). Unique, human-meaningful, and they sort
chronologically as plain strings — no separate "sort by date" logic. Collisions
within the same second are handled by appending `-1`, `-2`.

**Auto-derived titles.** The first user message is nearly always what the
conversation is "about", so no LLM call is needed to label it:

```
auto-derived title: 'How do I make a bechamel sauce for lasagna?'
```

**Atomic writes** — temp file + `os.replace`, the same pattern as Phase 11's
cache, for the same reason: a killed process must leave the old good file, not
a half-written one.

## 4. Security: a session id becomes a filename

```python
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")

def _path_for(self, session_id):
    if not _SAFE_ID.match(session_id or ""):
        raise SessionError(f"Unsafe session id: {session_id!r}")
    return os.path.join(self.directory, session_id + SESSION_FILE_SUFFIX)
```

Without this, `/open ../../config` would happily read (and later *write*)
outside the sessions directory. This is **path traversal**, and the reason it
matters here even in a small local project: ids arrive from user input and from
imported files, both of which are outside the program's control.

The rule to remember: *any time user-controlled data becomes part of a
filesystem path, validate it against an allowlist of safe characters* — not a
blocklist of bad ones, since blocklists always miss something.

Verified: `blocked path traversal: Unsafe session id: '../../config'`

## 5. Export / import, and why import always gets a new id

Export writes the identical JSON the store uses, so export and import are
symmetric — an exported file can be imported anywhere with no conversion.

Import, however, deliberately **discards the id in the file**:

```python
session = Session.from_dict(data, session_id=self.create().id)
```

If it kept the original id, importing a file from a classmate whose session id
happened to match one of yours would silently overwrite your conversation.
Importing is an additive operation; it should never be able to destroy
something.

Imported files also get validated, because unlike internally-written files they
come from outside:

```python
if not isinstance(messages, list) or not all(
    isinstance(m, dict) and "role" in m for m in messages
):
    raise SessionError("Session 'messages' must be a list of objects, each with a 'role'.")
```

Verified: `malformed import rejected: Session 'messages' must be a list of
objects, each with a 'role'.`

## 6. The CLI: a command dict instead of an if/elif chain

[`main.py`](../main.py) was restructured around a `ChatCLI` class:

```python
self.commands = {
    "/help":     (self.cmd_help,     "show this help"),
    "/sessions": (self.cmd_sessions, "list saved conversations"),
    "/open":     (self.cmd_open,     "<id> resume a saved conversation"),
    ...
}
```

Two benefits over `if user_input == "/help": ... elif ...`:

1. Adding a command is adding one dict entry.
2. **`/help` is generated by iterating the dict**, so it physically cannot
   drift out of date. Documentation that's derived from the code instead of
   written alongside it never goes stale.

Why a class rather than module-level globals? Because that's what makes
session switching cheap:

```python
def switch_to(self, session):
    self.session = session
    self.context.load_messages(session.messages)
    self.agent.token_tracker.restore(session.usage)
```

Only the *conversation state* is swapped. The knowledge base, embeddings,
retriever, and agent — the expensive things, ~26 embedded chunks — stay loaded.
Switching sessions is instant.

**Saving happens after every turn**, not on exit:

```python
def handle(self, user_input):
    ...
    response = self.agent.process_message(user_input)
    ...
    self.persist()
```

A crash, a closed terminal, or a power cut then costs at most the turn in
progress. And `Ctrl-C`/`Ctrl-D` are caught to exit the same way `/exit` does —
saved, not lost:

```python
except (EOFError, KeyboardInterrupt):
    print()
    break
```

If saving itself fails, it prints a warning and keeps going. Losing persistence
is bad; losing the conversation you're *currently having* because saving failed
is worse.

## 7. The bug this phase caught: UnicodeEncodeError

While testing, `/tokens` output vanished and `grep` reported "binary file
matches." Investigating:

```
stdout encoding: cp1252
em dash test: ?
```

The Windows console defaults to a legacy 8-bit codepage. My `—` (em dash) in
the token display was being mangled. Annoying, but cosmetic — so I checked how
bad it could actually get:

```
CRASH: UnicodeEncodeError -> 'charmap' codec can't encode character '\U0001f357'
```

**That's a real crash.** `\U0001f357` is 🍗. The model's output is arbitrary
text from a language model, and language models emit emoji constantly — so a
perfectly ordinary reply like *"Perfect roast chicken 🍗"* would kill the CLI
and lose the turn. Not theoretical: reachable on any default Windows install.

Two-part fix:

```python
def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
```

- `encoding="utf-8"` fixes it properly on capable terminals.
- `errors="replace"` is the safety net for terminals where it isn't —
  an unprintable character becomes a placeholder rather than an exception.
- The `try/except` covers non-standard streams (pipes, test doubles) that
  don't support reconfiguring.

I also replaced the `—` and `…` in the CLI's *own* strings with ASCII `-` and
`...`. The model's output can't be controlled, but my own strings can, and
there's no reason to spend the risk budget on decoration.

Verified afterwards — this now prints correctly instead of crashing:

```
AI: Perfect roast chicken 🍗 220C
```

**The general lesson:** anywhere untrusted-shaped data crosses a boundary
(here: model output → terminal), ask what the boundary can't represent. It's
the same class of thinking as the path-traversal check above.

## 8. How it was verified

Unit-level, against a throwaway directory:

| Check | Result |
|---|---|
| Save/load round trip preserves messages | ✅ |
| Title auto-derived from first user message | ✅ |
| Token totals + cost carry over on restore | ✅ (1,800 tokens, $0.001122) |
| System prompt regenerated, not persisted | ✅ |
| Multiple sessions listed newest-first | ✅ |
| Export → import preserves messages | ✅ |
| Import assigns a new id (no overwrite) | ✅ |
| Path traversal blocked | ✅ |
| Missing session → clean error | ✅ |
| Corrupt session file skipped, list still works | ✅ |
| Malformed import rejected | ✅ |

Live, against real Groq — the test that actually matters:

1. Session A: *"Remember: I am allergic to dairy."* → acknowledged.
2. `/new` → Session B: *"What should I have for lunch?"* → suggested roast
   chicken, **no mention of dairy**. Correct isolation between conversations.
3. **Quit the program entirely.** Restart. `/open 20260720-223449` →
   *"What dietary restriction did I tell you about?"*
   → **"You mentioned a dairy allergy, so I'll be suggesting dairy-free
   options."**

Memory survived a full process restart. That's the whole feature working
end-to-end.

## 9. What you can play with

- `/sessions` — the `*` marks the one you're in.
- `/export mychat.json`, then open the file: it's readable JSON you could
  hand-edit or email.
- `/import mychat.json` — comes back as a *new* session, original untouched.
- Delete `sessions/` entirely; the app starts clean with no errors.

## What's next

Phase 14: **Improved + Colored CLI**. The command infrastructure now exists but
looks plain, and long replies arrive as one unbroken wall of text. Next phase
adds ANSI color, word wrapping, and a nicer layout — still with zero
dependencies.
