# Phase 18 — Minimal Web UI (3p) + HTTP Backend (3p) + REST API (2p)

**Goal:** a browser front end for Chef Basil, without changing how the agent
works and without adding a single dependency.

**Run it:** `python serve.py`, then open <http://127.0.0.1:8000>.
The CLI (`python main.py`) still works exactly as before.

---

## 1. The refactor that had to come first

`main.py` had grown into two different jobs tangled together: *building the
application* (knowledge base, retriever, tools, agent, sessions) and *being a
CLI* (printing, reading input, slash commands). A web server needs the first
half and none of the second.

Copy-pasting the setup into `web_server.py` would mean every future change
gets made twice — and one of the two copies eventually gets forgotten. So the
application half moved into [`chat_service.py`](../chat_service.py):

```
ChatService  ──  build_knowledge_base, Retriever, discover_tools, LLMClient, SessionStore
   ↑                                    ↑
main.py (CLI)                    web_server.py (HTTP)
```

`ChatService` exposes what any front end needs — `send_message`,
`list_sessions`, `create_session`, `delete_session`, `describe_session`,
`stats` — and knows nothing about terminals or HTTP.

This is the "Scalability & Extensibility" criterion paying off again: a third
front end (a Discord bot, say) would import `ChatService` and write only its
own I/O.

## 2. Concurrency — the genuinely new problem

The CLI is single-threaded: one user, one message at a time. A web server is
not. `ThreadingHTTPServer` handles each request on its own thread, which is
**necessary** here — an LLM turn takes 3-7 seconds, and a single-threaded
server would block every other request during it, including the browser
loading the page.

But threads mean two requests could touch the same conversation at once. That
would corrupt it: the API requires tool results to directly follow the
assistant message that requested them, and two interleaved turns would break
that ordering.

So each conversation owns a lock, held for the *whole* turn:

```python
class ConversationState:
    def __init__(self, session):
        self.context = ConversationContext()
        ...
        self.lock = threading.Lock()
```

```python
with state.lock:
    reply = agent.process_message(message)
    ...save...
```

There is a **second, separate lock** guarding the dictionary of live sessions:

```python
self._states_lock = threading.Lock()
```

Two locks because they protect two different things. `_states_lock` guards
*which conversations exist*; each `state.lock` guards *one conversation's
messages*. If a single lock did both, a 5-second LLM turn in session A would
block someone merely creating session B. **Lock granularity is a design
decision, not an implementation detail.**

Verified live: three simultaneous messages to three different sessions all
returned correctly and concurrently.

Note what is *shared* rather than duplicated: the embedded knowledge base, the
retriever, the tools. Those are read-only after startup, so they're safe to
share and expensive to duplicate. Only per-conversation state is per-session.
That's what makes serving many sessions cheap.

## 3. The HTTP layer, with no framework

[`web_server.py`](../web_server.py) uses `http.server` from the standard
library. Flask would have been fewer lines, but `requirements.txt` is still
exactly one package (`requests`), and routing here is genuinely small:

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | the web UI |
| GET | `/api/sessions` | list conversations |
| POST | `/api/sessions` | create one (201) |
| GET | `/api/sessions/<id>` | one conversation with its messages |
| DELETE | `/api/sessions/<id>` | delete one |
| POST | `/api/sessions/<id>/messages` | send a message, get the reply |
| GET | `/api/stats` | performance, cache, knowledge base, tools |

This is REST in the plain sense: **nouns in the path, verbs in the HTTP
method.** `DELETE /api/sessions/x` rather than `POST /api/deleteSession`. The
benefit isn't purity — it's that the shape is predictable, so a client can
guess the next endpoint correctly.

### One place where errors become status codes

Every handler funnels through `_handle`:

```python
try:
    return self._send_json(status, action())
except SessionError as exc:
    self._send_error_json(404, str(exc))
except ValueError as exc:
    self._send_error_json(400, str(exc))
except Exception:
    logger.exception("Unhandled error serving %s", self.path)
    self._send_error_json(500, "Internal server error.")
```

Defining this once means the semantics can't drift between endpoints: a
missing session is *always* 404, bad input is *always* 400.

Note the last branch. The exception detail goes to the **log**, and the client
gets a generic message. Internal errors — file paths, stack traces, library
versions — are information about your system, and leaking them in an HTTP
response is a standard finding in a security review.

### Two limits worth having

```python
MAX_REQUEST_BYTES = 256 * 1024
```
Without a ceiling, a client can announce a huge `Content-Length` and exhaust
the server's memory.

```python
SERVER_HOST = "127.0.0.1"
```
Not `0.0.0.0`. **This API has no authentication, and anyone who can reach it
spends your Groq credit.** `127.0.0.1` is reachable only from this machine;
`0.0.0.0` would expose it to every device on the network — a coffee-shop wifi
away from being someone else's free LLM. If this ever needed to be remotely
reachable, authentication would have to come first.

`log_message` is also overridden, because `http.server`'s default prints
access logs straight to stderr, bypassing the structured JSON log from Phase
12. Now HTTP requests appear there too (verified: 30 `http_request` events).

## 4. The UI

One self-contained file: [`web/index.html`](../web/index.html). No build step,
no framework, no CDN.

- Sidebar of conversations with delete buttons; click to switch.
- Message bubbles, auto-growing composer, Enter to send / Shift+Enter for a
  newline.
- A "Chef Basil is thinking…" placeholder with animated dots, replaced by the
  reply — because a 5-second silent wait reads as "broken".
- Live token and cost counter under the composer.
- Light and dark themes via `prefers-color-scheme`.

### The security detail that matters most

```javascript
bubble.textContent = content;      // never innerHTML
```

The assistant's reply is arbitrary text from a language model, and the knowledge
base is a file anyone could edit. With `innerHTML`, a reply containing
`<img src=x onerror="...">` would **execute** in the browser. With
`textContent`, it renders as literal characters.

Verified directly:

```
renderedAsText: true, injectedElements: 0, scriptExecuted: false
```

This is the same principle as Phase 13's path-traversal check and the
UnicodeEncodeError fix: **at every boundary where data you don't control
crosses into a system that interprets it, ask what that system will
interpret.** A filesystem interprets `..`; a browser interprets `<`.

## 5. Session filtering — a small but deliberate choice

`describe_session` strips tool-plumbing messages:

```python
if m["role"] in ("user", "assistant") and m.get("content")
```

The conversation stored on disk includes assistant messages that *only*
request a tool (`content: None`) and the `role: "tool"` results. Those are
essential to the model and meaningless in a chat window. The API returns what
was *said*; the model still sees everything.

## 6. How it was verified

**REST API**, via curl:

| Test | Result |
|---|---|
| Create session → send message → read it back | ✅ full round trip |
| `GET /api/sessions` | ✅ list |
| Missing session | ✅ 404 with a clear message |
| Unknown endpoint | ✅ 404 |
| Empty message | ✅ 400 |
| `message` not a string | ✅ 400 |
| Malformed JSON body | ✅ 400 |
| No body at all | ✅ 400 |
| Path traversal (`../../config`, and URL-encoded) | ✅ 404, blocked at the route regex |
| 3 concurrent messages, 3 sessions | ✅ all correct |

**UI**, driven in a real browser:

- Page loads, sidebar populated from the API.
- Submitting a message → user bubble + thinking placeholder, Send disabled.
- Reply rendered, usage updated to `1552 tokens (1510 in / 42 out) - est. $0.0009`,
  Send re-enabled, sidebar title auto-derived from the first message.
- Switching sessions loads that conversation's history and marks it active.
- XSS attempt rendered inert.

The reply also displayed `220°C (425°F)` correctly — the Phase 13
UnicodeEncodeError problem is terminal-specific and simply doesn't exist in a
browser, which is UTF-8 throughout.

(Screenshots wouldn't capture in this environment — the tool timed out
repeatedly — so the UI was verified through the DOM and live interaction
instead. Open it yourself to see it.)

## 7. What you can play with

- `python serve.py` and `python main.py` read the **same** `sessions/`
  directory: start a conversation in the browser, resume it in the terminal.
- `curl http://127.0.0.1:8000/api/stats` — cache hit rate and stage timings
  as JSON.
- Try the API with no UI at all:
  ```
  curl -X POST http://127.0.0.1:8000/api/sessions
  curl -X POST -H "Content-Type: application/json" \
       -d '{"message":"hello"}' \
       http://127.0.0.1:8000/api/sessions/<id>/messages
  ```
- Change `SERVER_PORT` in `config.py` if 8000 is taken.

## What's next

The only item left from the plan is Phase 17: **Chunk Overlap + Retrieval
Threshold Tuning** — replacing the intuition-picked `MIN_SIMILARITY_THRESHOLD
= 0.5` with a number backed by an evaluation script.

---

# Addendum — two problems found by actually using it

Real use immediately exposed two things the tests hadn't.

## 1. `/stats` in the browser went to the language model

Typing `/stats` in the web UI sent it to Chef Basil, who politely replied
*"I don't have any information about /stats."* Correct behaviour from the
model, wrong behaviour from the product: slash commands are a **CLI**
feature, and the web UI silently inherited none of them while still
accepting the syntax.

Two fixes, and the ordering matters:

**A real affordance.** A "Stats" button in the sidebar, showing knowledge
base size, embedding cache hit rate, and per-stage timings. The
`/api/stats` endpoint already existed — this was presentation only, which
is exactly the payoff for having built a REST API rather than wiring the
UI straight into the service.

**Handle the slash locally.** Anything starting with `/` is now answered
by the page itself, pointing at the buttons:

```javascript
if (text.startsWith("/")) {
  addMessage("assistant", `"${text}" is a terminal command, ...`, "error");
  return;
}
```

It never reaches the API, so it costs no tokens and no waiting. **A wrong
guess about the interface shouldn't cost the user a paid round trip.**

One note on the stats panel: it builds its markup with `innerHTML`, which
Phase 18 above was emphatic about avoiding. The distinction is the *source
of the data* — these are numbers and stage names produced by our own code,
never user input or model output. That's what makes it safe, not
convenience. The comment in the source says so, because the next person to
read that file will otherwise see an inconsistency.

## 2. "Whoops, my kitchen line is down" was a lie

Sending a message returned the generic outage fallback. The log said why:

```
ERROR | LLM call failed: Groq API rate limit exceeded.
```

Not an outage — a **rate limit**, from my own testing burning through the
free tier. The system behaved correctly (it degraded instead of crashing),
but told the user something false and unactionable. "Try again in a
moment" is wrong advice if the quota resets in an hour.

### Distinguishing the case

`RateLimitError` ([errors.py](../errors.py)) subclasses
`LLMUnavailableError` — the same trick as `ToolCallValidationError` in
Phase 16, so any caller that doesn't know about the specific case still
handles it safely as "the LLM call failed."

It carries `retry_after`, read from Groq's own `retry-after` header.
**Trusting the server's number beats guessing**: it knows when the quota
resets. The message fills in accordingly:

> *"Phew - I've been cooking a bit too fast and hit my usage limit with
> the recipe brain. Give me about 47 seconds. Nothing is broken; I just
> need to let the stove cool down."*

Honest about what happened, specific about the wait, and explicit that
nothing is broken.

### Retrying, but only what's worth retrying

Many 429s and 5xxs are transient, so `LLMClient` now retries:

```python
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
```

A 400 or 401 is **not** in that set, on purpose: a malformed request or a
bad API key will fail identically no matter how many times it's sent, so
retrying only wastes the user's time.

Backoff is exponential (1s, 2s, 4s) *unless* the server named a figure,
which is always more accurate. And there's a ceiling:

```python
if wait > LLM_MAX_RETRY_WAIT_SECONDS:   # 8s
    break
```

If the quota resets in 600 seconds, blocking for 600 seconds is far worse
than an honest message. **A retry policy without a wait ceiling is just a
hang with extra steps.**

Verified against a fake HTTP layer (no quota spent, no real waiting):

| Scenario | Result |
|---|---|
| 429 then success | ✅ retried transparently, 2 attempts |
| Persistent 429, `retry-after: 42` | ✅ `RateLimitError(retry_after=42)` |
| `retry-after: 600` | ✅ gives up immediately, doesn't block |
| 503 twice then success | ✅ 3 attempts, backoff 1s → 2s |
| 401 | ✅ 1 attempt, no retry |

## Verified in the browser afterwards

- `/stats` → answered locally, no API call.
- Stats button → `facts 12 | procedure chunks 14 | tools 4 | cached vectors 59 | hit rate 100%`.
- Normal chat still works, including Romanian with diacritics:
  *"Carnea se odihnește după gătit pentru a permite redistribuirea sucurilor..."*

The wider point: both of these were invisible to my test suite because the
tests exercised what I *built*, and the user exercised what they
*expected*. Those aren't the same thing, and the gap between them is where
most usability bugs live.

---

# Addendum 2 — "Where is the Stats button?" and real slash commands

## The button was there. The browser was lying.

Inspecting the live page found it exactly where it belonged:

```
footerTop: 438, footerBottom: 720, buttonVisible: true
```

The page being *served* had the button; the page being *displayed* was a
cached copy from before the edit. `http.server` sends no cache headers, so
the browser was free to reuse the old HTML.

This is worth more than a shrug, because it means **every future edit to
`index.html` would silently do nothing** until someone thought to
hard-refresh. The fix is one header on every response:

```python
self.send_header("Cache-Control", "no-store, must-revalidate")
```

Nothing this server returns should ever be cached: API responses are live
state, and the UI is under active development. A cached development server
doesn't just waste time — it makes you debug code that isn't running.

(Also noted while verifying: `curl -I` returned nothing, because
`BaseHTTPRequestHandler` has no `do_HEAD`. Harmless for a browser, which
uses GET, but a reminder that a HEAD request is a real HTTP method a client
might use.)

## Slash commands, for real this time

The previous addendum made `/stats` fail *politely*. That was the wrong
call: the commands already exist in the CLI, the REST API already exposes
everything they need, and muscle memory doesn't care which front end you're
looking at. So the web UI now has the same commands:

| Command | Does |
|---|---|
| `/help` | list commands |
| `/stats` | knowledge base, cache hit rate, stage timings |
| `/tokens` | usage and estimated cost for this conversation |
| `/sessions` | list conversations, `*` marks the current one |
| `/new` | start a conversation |
| `/open <id>` | resume one |
| `/delete <id>` | delete one |
| `/export` | download this conversation as JSON |
| `/import` | upload a conversation file |

The structure deliberately mirrors [`main.py`](../main.py) — a dict of
`{name: [handler, description]}`, with `/help` generated by iterating it, so
the help text cannot drift out of date. Same idea, different language.

**Every command runs against the REST API. None of them call the LLM.** A
mistyped command costs nothing and returns instantly, which is the whole
argument for handling them client-side rather than letting the model guess
what `/tokens` meant.

Two browser-specific details that have no CLI equivalent:

**Export** — a web page cannot write to disk. The JSON is turned into an
in-memory `Blob`, handed to a synthetic `<a download>`, and clicked:

```javascript
const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
link.download = `chef-basil-${currentSession}.json`;
link.click();
URL.revokeObjectURL(url);
```

`revokeObjectURL` releases the memory; the download is already queued by
then, so it isn't cancelled.

**Import** — file pickers can only be opened by a genuine user gesture, so
a hidden `<input type="file">` is created and clicked inside the same event
that ran the command. Opening one from, say, a timer would be blocked by the
browser.

### Two new endpoints to support them

```
GET  /api/sessions/<id>/export     the full stored session
POST /api/sessions/import          create a new session from one
```

`export` deliberately returns the **raw** stored shape — including the tool
messages that `describe_session` hides from the chat view — because an
export is meant to be re-importable, and a conversation stripped of its tool
calls wouldn't replay the same way.

`import` reuses `Session.from_dict` for validation and always mints a fresh
id, exactly like the CLI's `/import`: an import must never overwrite an
existing conversation.

One small error-mapping detail: `Session.from_dict` raises `SessionError`,
which `_handle` maps to **404** — right for "session not found", wrong for
"you uploaded a malformed file". So the import handler converts it to a
`ValueError`, which maps to **400**. Same exception, different meaning
depending on where it came from; the status code should reflect the meaning,
not the type.

### Verified in the browser

```
/help      -> lists all 9 commands
/stats     -> 12 facts, 14 chunks, 4 tools, 60 vectors, 96% hit rate, timings
/tokens    -> usage + cost for the current conversation
/sessions  -> list with * marking the current one
/open <id> -> loads that conversation's history, sidebar updates
/open nosuchsession -> "No session named 'nosuchsession'."
/delete <other>     -> deleted, list refreshes
/delete <current>   -> "That's the conversation you're in - use /new first."
/bogus     -> "Unknown command. Type /help..."
/export    -> downloaded chef-basil-20260720-232538.json (2 messages)
```

API round trip verified separately with curl: export → import produces a new
id with the messages intact, and importing `{"messages": ["bad"]}` returns
**400** with a readable reason rather than a 500.

The rate-limit work from the previous addendum also got an unplanned live
test during this — the real message, with Groq's own number:

> *"Phew - I've been cooking a bit too fast and hit my usage limit with the
> recipe brain. Give me about 257 seconds."*
