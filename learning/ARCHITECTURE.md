# How Chef Basil Works — a complete guide

A walkthrough of every file, system, and idea in this project, written to be
read start to finish or dipped into.

> Diagrams below are ASCII (readable anywhere) plus a couple of Mermaid ones,
> which render in VS Code's markdown preview (Ctrl+Shift+V) and on GitHub.
>
> For *why* each piece was built the way it was, see [`docs/`](README.md) — one
> file per phase, in build order. This document describes the **finished
> system**; those describe **how it got there**.

---

## 1. The 30-second version

Chef Basil is a chatbot with a cooking persona that answers from a small
private library of recipes and facts, and can call Python functions when a
question needs real computation.

Four ideas carry the whole project:

| Idea | In one sentence |
|---|---|
| **Persona** | A text file defines who the assistant is; it's prepended to every request. |
| **RAG** (Retrieval-Augmented Generation) | Before answering, search a local knowledge base and paste the relevant bits into the prompt. |
| **Tool calling** | The model can ask the program to run a function (convert units, scale a recipe) and then use the result. |
| **The agent loop** | Repeat "ask model → run tools → feed results back" until the model has an answer. |

Everything else — caching, sessions, metrics, retries, the web UI — is
machinery that makes those four reliable and observable.

---

## 2. Map of the system

```
                        ┌──────────────────────┐   ┌──────────────────────┐
   FRONT ENDS           │      main.py         │   │  serve.py            │
   (what a user talks   │   command-line UI    │   │  web_server.py       │
    to; interchangeable)│                      │   │  web/index.html      │
                        └──────────┬───────────┘   └──────────┬───────────┘
                                   │                          │
                                   └────────────┬─────────────┘
                                                ▼
                        ┌───────────────────────────────────────────────┐
   SERVICE LAYER        │              chat_service.py                  │
   (builds everything   │  ChatService: sessions, locks, one agent      │
    once, serves many   │  stack shared by every conversation           │
    conversations)      └───────────────────────┬───────────────────────┘
                                                ▼
                        ┌───────────────────────────────────────────────┐
   THE AGENT            │                  agent.py                     │
   (orchestrates one    │  retrieve → call LLM → run tools → repeat      │
    turn from start     │  → answer.  Handles every failure mode.       │
    to finish)          └───┬──────────┬───────────┬───────────┬────────┘
                            │          │           │           │
              ┌─────────────┘          │           │           └──────────────┐
              ▼                        ▼           ▼                          ▼
    ┌──────────────────┐   ┌────────────────┐  ┌──────────────┐  ┌────────────────────┐
    │ conversation_    │   │  retriever.py  │  │  tools/      │  │  llm_client.py     │
    │ context.py       │   │                │  │  registry.py │  │                    │
    │                  │   │  ranks + filt- │  │  discovers   │  │  HTTP to Groq,     │
    │ message history, │   │  ers knowledge │  │  every tool  │  │  retries, errors   │
    │ system prompt,   │   └───────┬────────┘  └──────┬───────┘  └─────────┬──────────┘
    │ trimming         │           │                  │                    │
    └──────────────────┘           ▼                  ▼                    ▼
                          ┌──────────────────┐  ┌───────────┐    ┌──────────────────┐
                          │ knowledge/       │  │ 4 tools   │    │  Groq API        │
                          │  registry.py     │  │           │    │  (llama-3.3-70b) │
                          │  chunker.py      │  └───────────┘    └──────────────────┘
                          │  prompt_loader   │
                          │  facts/*.json    │
                          │  procedures/*.md │
                          │  prompts/*.md    │
                          └────────┬─────────┘
                                   ▼
                          ┌──────────────────┐        ┌──────────────────┐
                          │ embeddings_      │───────▶│  Ollama (local)  │
                          │ client.py        │        │  bge-m3          │
                          │ embedding_cache  │        └──────────────────┘
                          └──────────────────┘

   CROSS-CUTTING (used by everything):
     config.py          every setting in one place
     errors.py          the exception types
     observability.py   structured logging + timings
     token_tracker.py   token counting + cost
     session_store.py   saving/loading conversations
```

**Read the arrows as "uses".** Nothing points back up: the knowledge base
doesn't know an agent exists, and the agent doesn't know whether it's being
driven by a terminal or a browser. That one-directional flow is what lets you
swap or test any layer in isolation.

---

## 3. Every file, in one line each

### The core loop

| File | Responsibility |
|---|---|
| [`agent.py`](../agent.py) | Runs one turn: retrieval → LLM → tools → repeat → answer. The heart of the project. |
| [`conversation_context.py`](../conversation_context.py) | Holds the message list, builds the system prompt, trims old turns. |
| [`llm_client.py`](../llm_client.py) | Talks HTTP to Groq. Retries, timeouts, turns HTTP errors into meaningful exceptions. |
| [`chat_service.py`](../chat_service.py) | Builds the whole stack once; serves many conversations safely across threads. |

### Knowledge and retrieval

| File | Responsibility |
|---|---|
| [`knowledge/prompt_loader.py`](../knowledge/prompt_loader.py) | Loads the persona text. |
| [`knowledge/registry.py`](../knowledge/registry.py) | Turns files on disk into a uniform list of `{id, text, metadata}` entries. |
| [`knowledge/chunker.py`](../knowledge/chunker.py) | Splits long markdown documents into retrievable pieces. |
| [`embeddings_client.py`](../embeddings_client.py) | Turns text into vectors via Ollama; cosine similarity; ranking. |
| [`embedding_cache.py`](../embedding_cache.py) | Stores computed vectors on disk so they're never recomputed. |
| [`retriever.py`](../retriever.py) | Merges facts + procedures, ranks them, drops anything irrelevant. |
| [`bootstrap.py`](../bootstrap.py) | Startup: load and embed the whole knowledge base. |

### Tools

| File | Responsibility |
|---|---|
| [`tools/tool.py`](../tools/tool.py) | The `Tool` class: name, description, JSON schema, callback. |
| [`tools/registry.py`](../tools/registry.py) | Finds every tool automatically — no list to maintain. |
| [`tools/unit_converter_tool.py`](../tools/unit_converter_tool.py) | Mass / volume / temperature conversions. |
| [`tools/recipe_scaler_tool.py`](../tools/recipe_scaler_tool.py) | Rescales ingredient lists between serving counts. |
| [`tools/kb_search_tool.py`](../tools/kb_search_tool.py) | Lets the model search the knowledge base with its own query. |
| [`tools/lucky_number_tool.py`](../tools/lucky_number_tool.py) | The original lab example tool. |
| [`tool_call_recovery.py`](../tool_call_recovery.py) | Repairs tool calls the model wrote as plain text. |

### Supporting systems

| File | Responsibility |
|---|---|
| [`config.py`](../config.py) | Every setting, with comments explaining each choice. Reads the API key from the environment. |
| [`tests/test_embeddings_client.py`](../tests/test_embeddings_client.py) | Unit tests for `cosine_similarity` (100% covered). |
| [`errors.py`](../errors.py) | Custom exception types and their hierarchy. |
| [`observability.py`](../observability.py) | JSON-lines logging + per-stage performance timing. |
| [`token_tracker.py`](../token_tracker.py) | Accumulates tokens, estimates cost. |
| [`session_store.py`](../session_store.py) | Saves/loads/exports conversations as JSON files. |

### Front ends

| File | Responsibility |
|---|---|
| [`main.py`](../main.py) | The CLI: input loop, slash commands. |
| [`serve.py`](../serve.py) | Starts the web server. |
| [`web_server.py`](../web_server.py) | HTTP routing, REST endpoints, JSON, status codes. |
| [`web/index.html`](../web/index.html) | The entire web UI: markup, styling, and logic in one file. |

---

## 4. The life of one message

This is the single most useful thing to understand. Everything else is a
detail of one of these steps.

**You type:** *"How do I roast a chicken?"*

```
 1. RETRIEVE          Your question → embedding vector (Ollama)
                      Compare against all 26 knowledge base vectors
                      Keep the top 3 scoring above 0.5
                      → roast_chicken#1 (0.77), #0 (0.71), #2 (0.69)

 2. BUILD THE PROMPT  system message = persona + those 3 chunks
                      (replaced in place — never appended, never accumulates)

 3. ASK THE MODEL     Send [system, ...history, your message] + tool schemas
                      to Groq

 4. BRANCH            Did the model ask for tools?
                       ├── No  → it answered. Go to step 6.
                       └── Yes → run them (in parallel if several),
                                 append the results to the history,
                                 GO BACK TO STEP 3.        ← the agent loop
                                 (at most 5 times)

 5. TRACK             Record tokens + cost + timings for every call made

 6. PERSIST & SHOW    Save the conversation to sessions/<id>.json
                      Print/display the reply
```

The same flow as a diagram:

```mermaid
sequenceDiagram
    participant U as You
    participant A as agent.py
    participant R as Retriever
    participant O as Ollama
    participant G as Groq
    participant T as Tools

    U->>A: "How do I roast a chicken?"
    A->>R: search(question)
    R->>O: embed the question
    O-->>R: vector
    R-->>A: top 3 chunks above threshold
    A->>A: rebuild system prompt with those chunks

    loop up to MAX_TOOL_ITERATIONS (5)
        A->>G: messages + tool schemas
        G-->>A: answer OR tool calls
        alt model requested tools
            A->>T: run them (concurrently)
            T-->>A: results
            A->>A: append results, loop again
        else model answered
            A->>U: reply
        end
    end
```

---

## 5. The subsystems

### 5.1 Knowledge base — three kinds of content

The word "knowledge base" covers three things that behave **differently**:

```
knowledge/
├── prompts/persona.md     ── WHO the assistant is
│                             Always in the prompt. Never chunked or searched.
│
├── facts/facts.json       ── SHORT, self-contained statements
│                             Already atomic → 1 fact = 1 searchable entry.
│                             12 of them.
│
└── procedures/*.md        ── LONG documents (recipes, techniques)
                              Too big to use whole → chunked first.
                              3 files → 14 searchable chunks.
```

Facts and procedures are loaded by **registries** that normalize both into the
same shape:

```python
{"id": "roast_chicken#1", "text": "...", "metadata": {...}, "embedding": [...]}
```

That uniformity is the point. Once loaded, nothing downstream — embedding,
ranking, filtering — needs to know or care which kind it's looking at.

### 5.2 Chunking — why long documents get split

If you retrieve a whole 3,000-word recipe file to answer "what temperature?",
you pay for 3,000 words of tokens and bury the answer in noise. So documents
are split into pieces small enough to be precise.

The strategy: **split on `##` headings**, because a recipe's headings already
mark meaningful boundaries (Ingredients / Steps / Tips / Storage). If a section
is still over 800 characters, it's split further at paragraph breaks.

```
roast_chicken.md                     →  roast_chicken#0  "Roast Chicken - Ingredients ..."
├── ## Ingredients                      roast_chicken#1  "Roast Chicken - Steps ..."
├── ## Steps                            roast_chicken#2  "Roast Chicken - Tips ..."
└── ## Tips
```

Each chunk keeps its document title in the text, so a chunk retrieved on its
own still says what recipe it belongs to.

### 5.3 Embeddings — turning meaning into numbers

An **embedding** is a list of numbers (1,024 of them, from `bge-m3`)
representing a piece of text's meaning. Texts about similar things get similar
numbers — even with no words in common.

**Cosine similarity** measures the angle between two such vectors:

```
   1.0  identical meaning
   0.7  clearly related        ← "bechamel sauce" vs "white sauce with milk"
   0.5  loosely related        ← our cutoff
   0.0  unrelated              ← "roast chicken" vs "World Cup"
```

That's what makes search *semantic*: asking about "the white sauce with milk"
finds the béchamel chunk even though it never uses those exact words.

**The cache.** Embedding is a pure function — same text + same model = same
vector, always. So [`embedding_cache.py`](../embedding_cache.py) stores every
result in `.cache/embeddings.json`, keyed by `sha256(model + text)`.

```
first run:   26 vectors computed via Ollama   →  103 seconds
later runs:  26 vectors read from disk        →  0.036 seconds
```

There's no cache-invalidation logic, and none is needed: **edit a recipe and
the text changes, so the hash changes, so the key changes, so it's a miss.**
A stale vector can't be served because it isn't reachable. Edit one chunk and
only that chunk is recomputed.

### 5.4 Retrieval — deciding what's relevant

[`retriever.py`](../retriever.py) does three things:

1. **Merge** facts + procedure chunks into one pool (26 entries).
2. **Rank** all of them by cosine similarity to your question.
3. **Filter** — keep the top `RETRIEVAL_TOP_K` (3), then drop anything below
   `MIN_SIMILARITY_THRESHOLD` (0.5).

Step 3 is the interesting one. **Returning nothing is a valid, useful answer.**
If you ask about the World Cup, everything scores low, the list comes back
empty, and the system prompt gets:

> *"No matching recipe or fact was found... Answer from general culinary
> knowledge, and be clear that this isn't coming from a specific stored
> recipe."*

Without that, the model would be handed three irrelevant chunks and might
present them as if they were sourced. **An honest "I don't have that" beats a
confident wrong answer.**

### 5.5 The conversation context and the dynamic system prompt

`ConversationContext.messages` looks like this:

```
[0]  system      persona + THIS turn's retrieved chunks   ← rebuilt every turn
[1]  user        "How do I roast a chicken?"
[2]  assistant   "Preheat to 220°C..."
[3]  user        "What about the sauce?"
[4]  assistant   {tool_calls: [...]}                       ← model wants a tool
[5]  tool        "Bechamel: 50g butter, 50g flour..."      ← the tool's result
[6]  assistant   "For a béchamel, you'll want..."
```

**Index 0 is special.** It is *replaced* every turn, never appended to. If
retrieved chunks were appended as new messages instead, every turn's chunks
would pile up forever — the prompt would grow without bound and you'd pay for
old, irrelevant context on every request.

**Context recycling.** When the estimated history exceeds
`CONTEXT_TOKEN_LIMIT` (6,000 tokens), the oldest *whole turns* are dropped:

```
before: [system][turn 1][turn 2][turn 3][turn 4]     7,200 tokens — over budget
after:  [system]        [turn 2][turn 3][turn 4]     5,100 tokens — fine
```

Whole turns, never split — because messages 4, 5, 6 above are a unit. Removing
the tool result but keeping the request would make the conversation invalid.

### 5.6 Tools — letting the model run code

A `Tool` is four things:

```python
Tool(
    name="convert_units",           # what the model calls it
    description="Convert between cooking units...",   # when to use it
    parameters={...JSON Schema...}, # what arguments it takes
    callback=convert_units,         # the actual Python function
)
```

The name, description, and schema are sent to the model. The callback never
is — the model asks for a call by name, and *your code* runs it.

**Why use a tool instead of letting the model do it?** Because the model is
plausible, not exact. Asked to convert 2 cups to ml, it will confidently say
470, or 473, or 475. A tool says 473.18 every single time and you can check
the conversion factor in the source.

**Discovery.** [`tools/registry.py`](../tools/registry.py) imports every module in
`tools/` and collects what it finds. Adding a tool is creating a file — there
is no list to update. Modules publish either:

- a module-level `Tool` instance (simple tools), or
- a `build_tool(services)` factory, for tools needing live dependencies —
  `kb_search_tool` needs the `Retriever`, which doesn't exist at import time.
  A factory may return `None` meaning "my dependency is missing, skip me."

### 5.7 The agent loop — multi-step and parallel

```
        ┌─────────────────────────────────────────────┐
        │  round 1..5                                 │
        │                                             │
        │   ask the model (with tool schemas)         │
        │              │                              │
        │       ┌──────┴───────┐                      │
        │       ▼              ▼                      │
        │  answered?      wants tools?                │
        │       │              │                      │
        │       │      run them CONCURRENTLY          │
        │       │              │                      │
        │       │      append results to history      │
        │       │              │                      │
        │       │              └──── loop ────────────┤
        │       ▼                                     │
        │    return the answer                        │
        └─────────────────────────────────────────────┘
                       │
              budget exhausted?
                       ▼
          ask once more with NO tools offered
          → forces a plain answer from what it has
```

**Multi-step** matters when one tool's input depends on another's output:

> *"Look up the roast chicken recipe, then scale it to 8 servings."*

Round 1 searches the knowledge base. Round 2 scales **the ingredients that
search returned**. With only one round, the model would have to guess the
ingredients before searching for them.

**Parallel** matters when tools are independent. Tools requested in the same
round were all chosen *before* any results came back, so they can't depend on
each other — running them at once is always safe. Measured: three 500 ms tools
finish in 565 ms instead of 1,500 ms.

Threads work here (despite Python's GIL) because tool time is mostly *waiting*
on network I/O, and a thread waiting on I/O releases the GIL.

**The loop is bounded** by `MAX_TOOL_ITERATIONS = 5`, because every round is a
real, paid API call. An unbounded loop with a confused model spends money
forever.

### 5.8 Tokens and cost

Groq returns a `usage` object with every response. `TokenUsageTracker`
accumulates it and multiplies by a price table in `config.py`:

```
prompt_tokens     × $0.59 per million    (input — what you send)
completion_tokens × $0.79 per million    (output — what it writes)
```

Input tokens dominate, because every request resends the whole conversation
plus the persona plus retrieved chunks. **That's why retrieval is filtered and
history is trimmed** — those aren't tidiness, they're the cost control.

### 5.9 Error handling — the ladder

This is the most thoroughly built part of the project, because talking to a
network service and a language model means *everything* fails eventually.

```
errors.py
    Exception
     ├── EmbeddingsUnavailableError      Ollama is down
     └── LLMUnavailableError             Groq problem (generic)
          ├── RateLimitError             429 — carries retry_after
          └── ToolCallValidationError    400 — carries the rejected call
```

The subclassing matters: code that only catches `LLMUnavailableError` still
handles the two specific cases safely. A new error type can never escape
uncaught.

What happens for each failure:

| Failure | Response |
|---|---|
| Ollama unreachable at startup | Load what's possible, log it, keep running with a degraded knowledge base |
| Ollama unreachable at query time | Treated as "found nothing" → the no-knowledge fallback |
| Groq rate limit (429) | Retry with backoff; if it persists, an honest message *with the wait time* |
| Groq server error (5xx) | Retry up to 2 times, exponential backoff |
| Groq 400 / 401 | **No retry** — it'll fail identically every time |
| Model wrote a tool call as text | [`tool_call_recovery.py`](../tool_call_recovery.py) parses it and continues |
| Groq rejected the model's tool call | Recover the intended call from `failed_generation`, continue |
| Tool raised an exception | The error text is returned *to the model* as the tool result |
| Tool called with bad arguments | Same — the model reads the message and can retry correctly |
| Tool loop exhausted | Ask once more with no tools → forces a plain answer |
| A save fails | Warn, but never lose the reply the user just paid for |

The recurring principle: **degrade, don't crash.** And, where the failure is
the model's fault, *tell the model* — it's the only thing that can correct it.

### 5.10 Sessions

One JSON file per conversation in `sessions/`:

```json
{
  "schema_version": 1,
  "id": "20260720-230212",
  "title": "why pat a chicken dry before roasting?",
  "created_at": "...", "updated_at": "...",
  "usage": { "prompt_tokens": 1510, "completion_tokens": 42, ... },
  "messages": [ ... ]
}
```

**What is deliberately not saved: the system prompt.** It's regenerated from
today's persona and this turn's retrieval. Saving it would resurrect yesterday's
persona and yesterday's search results.

> The rule: **persist only what cannot be regenerated.**

Saving happens after *every turn*, so a crash costs at most the turn in
progress. Ids are timestamps, so they sort chronologically for free. Writes are
atomic (temp file + rename) so an interrupted write can't corrupt the file.

Session ids become filenames, so they're validated against
`^[A-Za-z0-9_-]+$` — otherwise `/open ../../config` would read outside the
sessions directory.

### 5.11 Observability

Two audiences, two formats, one `logger.info()` call:

```
console  →  WARNING and above, plain text     (a human is watching)
file     →  INFO and above, JSON lines        (a machine will parse it)
```

`logs/agent.jsonl` gets one JSON object per line:

```json
{"timestamp":"...","level":"INFO","logger":"agent","message":"retrieved 3 entries",
 "event":"retrieval","result_count":3,"top_ids":["roast_chicken#1",...],
 "top_scores":[0.759,0.695,0.681]}
```

Named fields mean *"average retrieval time"* is a query, not a regex over prose.

Every turn is fully reconstructable, because all four halves of a conversation
are recorded:

| Event | What it holds |
|---|---|
| `user_message` | the question, logged before anything is done with it |
| `retrieval` | which chunks matched, and their scores |
| `tool_call` / `tool_result` | each tool, its arguments, and what it returned |
| `assistant_message` | the answer the user actually saw |

`assistant_message` is logged at the single exit point of `process_message`,
not next to the successful return inside the loop. Every path out of a turn —
a normal answer, a rate-limit fallback, an exhausted tool budget — passes
through that one line, so the log can never contain a question with no
recorded answer.

`PerformanceMetrics` times each stage as a context manager, so a stage that
*fails* is still measured — usually the measurement you most want:

```
stage                  calls    avg ms    min ms    max ms
knowledge_base_build       1       4.2       4.2       4.2
llm_call                   2    1415.6     873.6    1957.6
retrieval                  2    4443.2    3281.6    5604.7   ← the real bottleneck
tool_execution             1       0.6       0.6       0.6
turn_total                 2    6454.8    5246.0    7663.5
```

That table produced the project's most surprising finding: **retrieval is
slower than the LLM**, because embedding one question through Ollama on CPU
takes seconds while the cosine math takes 69 ms.

### 5.12 The two front ends

Both drive the same `ChatService`. Neither contains any agent logic.

```
main.py (CLI)                    web_server.py + web/index.html
   │                                    │
   ├── input() loop                     ├── ThreadingHTTPServer
   ├── slash commands                   ├── REST endpoints
   └── prints to terminal               └── browser renders JSON
                    \                  /
                     └── ChatService ──┘
```

**REST endpoints:**

| Method | Path | Does |
|---|---|---|
| GET | `/` | the web UI |
| GET | `/api/sessions` | list conversations |
| POST | `/api/sessions` | create one |
| GET | `/api/sessions/<id>` | one conversation + messages |
| DELETE | `/api/sessions/<id>` | delete one |
| POST | `/api/sessions/<id>/messages` | send a message, get a reply |
| GET | `/api/sessions/<id>/export` | full session JSON |
| POST | `/api/sessions/import` | create from an exported file |
| GET | `/api/stats` | timings, cache, knowledge base, tools |

**Concurrency.** The web server is threaded, so two requests could touch one
conversation at once. Two separate locks prevent that:

- one lock guards **which conversations exist**
- each conversation has its own lock guarding **its messages**

Separate, because otherwise a 5-second LLM turn in conversation A would block
someone merely creating conversation B.

The knowledge base, retriever, and tools are *shared* — read-only after
startup, expensive to duplicate.

**Security notes.** Bound to `127.0.0.1` only: the API has no authentication
and anyone who reaches it spends your Groq credit. The UI uses `textContent`,
never `innerHTML`, for anything the model wrote — otherwise a reply containing
`<img src=x onerror=...>` would execute in your browser.

---

## 6. What lives on disk

```
lab_5_skel/
├── knowledge/          ← YOU EDIT THIS. The source of truth.
│   ├── prompts/persona.md
│   ├── facts/facts.json
│   └── procedures/*.md
│
├── tests/              ← unit tests (py -m pytest)
│
├── sessions/           ← generated: one JSON per conversation
├── logs/agent.jsonl    ← generated: structured log
├── .cache/             ← generated: embedding vectors
│
└── docs/               ← the build history, one file per phase
```

The three generated directories are gitignored and **always safe to delete** —
the app rebuilds them. Deleting `.cache/` just costs one slow startup.

---

## 7. Every setting, and what happens if you change it

All in [`config.py`](../config.py).

| Setting | Default | Effect of changing it |
|---|---|---|
| `GROQ_API_KEY` | *(read from the environment)* | Deliberately **not** stored in this file — `config.py` is tracked by git, and a key written here gets committed and published. Set the `GROQ_API_KEY` environment variable instead. |
| `GROQ_MODEL_NAME` | `llama-3.3-70b-versatile` | Different chat model. Update `GROQ_PRICING` too or cost estimates break. |
| `EMBEDDINGS_MODEL` | `bge-m3:latest` | Different embedding model. Invalidates the cache automatically (model is in the key). |
| `RETRIEVAL_TOP_K` | `3` | More chunks per answer: better recall, more tokens, higher cost. |
| `MIN_SIMILARITY_THRESHOLD` | `0.5` | Higher = stricter, more "I don't have that". Lower = more noise. **Not yet tuned.** |
| `CONTEXT_TOKEN_LIMIT` | `6000` | How much history is kept. Higher = better memory, higher cost per turn. |
| `MAX_TOOL_ITERATIONS` | `5` | How many tool rounds per message. `1` disables multi-step chains. |
| `TOOL_PARALLEL_ENABLED` | `True` | `False` runs tools one at a time — useful for comparing timings. |
| `LLM_MAX_RETRIES` | `2` | Retries on 429/5xx only. |
| `LLM_MAX_RETRY_WAIT_SECONDS` | `8` | Never block the user longer than this waiting to retry. |
| `EMBEDDINGS_CACHE_ENABLED` | `True` | `False` forces re-embedding every startup (~103s). |
| `LOG_CONSOLE_LEVEL` | `"WARNING"` | Set to `"INFO"` to watch every stage happen live. |
| `SERVER_PORT` | `8000` | Change if the port is taken. |
| `SERVER_HOST` | `"127.0.0.1"` | **Leave it.** `0.0.0.0` exposes an unauthenticated API to your network. |

---

## 8. How to extend it

### Add a fact
Append to `knowledge/facts/facts.json`:
```json
{ "id": "f13", "category": "technique", "text": "Resting meat lets juices redistribute." }
```
Restart. It's embedded and searchable. **Nothing else changes.**

### Add a recipe
Drop a `.md` file in `knowledge/procedures/`, using `##` headings. It's picked
up, chunked, and embedded automatically. Only the new chunks are embedded —
everything else comes from cache.

### Add a tool
Create `tools/my_tool.py`:
```python
from .tool import Tool

def shout(text):
    return text.upper()

shout_tool = Tool(
    name="shout",
    description="Convert text to upper case.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string", "description": "text to shout"}},
        "required": ["text"],
    },
    callback=shout,
)
```
Restart. It appears in the `Tools loaded:` banner. **There is no list to update.**

If your tool needs something from the app (the retriever, the session store),
export `build_tool(services)` instead — see `tools/kb_search_tool.py`.

### Add a front end
Import `ChatService`, call `send_message()`. You write only your own I/O.

---

## 9. Running it

```bash
pip install -r requirements.txt      # requests (+ pytest for the tests)
ollama pull bge-m3                   # embeddings model
ollama serve                         # must be running

# The API key is read from the environment, never from a file in the repo:
export GROQ_API_KEY="gsk_..."              # bash / zsh
$env:GROQ_API_KEY = "gsk_..."              # PowerShell

python main.py                       # CLI
python serve.py                      # web UI at http://127.0.0.1:8000
python -m pytest                     # tests
```

If `GROQ_API_KEY` isn't set, both entry points say so and stop immediately
(`config.check_api_key`), instead of failing with an HTTP 401 a minute later
once the knowledge base has finished loading.

Both share the same `sessions/` directory — start a conversation in the
browser, continue it in the terminal.

**Commands** (identical in both): `/help` `/stats` `/tokens` `/sessions`
`/new` `/open <id>` `/delete <id>` `/export` `/import`

First run takes ~100 seconds (embedding the knowledge base). Every run after
that starts instantly.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Token** | ~4 characters of text. What you're billed for. |
| **Embedding** | A list of numbers representing text's meaning. 1,024 of them here. |
| **Cosine similarity** | How close two embeddings are: 1.0 identical, 0.0 unrelated. |
| **Chunk** | A piece of a document, small enough to retrieve precisely. |
| **RAG** | Retrieval-Augmented Generation: search first, then answer using what you found. |
| **System prompt** | Instructions prepended to every request; the model treats it as authoritative. |
| **Tool / function calling** | The model requests that your code run a function, then uses the result. |
| **Agent loop** | Repeating ask→act→observe until the model can answer. |
| **Fallback** | Sensible behaviour when something fails, instead of crashing. |
| **Context window** | The maximum text a model can consider at once. |

---

## 11. Where to read more

[`docs/README.md`](README.md) indexes the whole build history and lists
the recurring themes. Each phase document explains the reasoning, the
alternatives considered, the bugs found, and how each piece was verified:

| Phase | Topic |
|---|---|
| [01](phase-01-groq-migration.md)–[02](phase-02-knowledge-base-skeleton.md) | Groq setup, knowledge base skeleton |
| [03](phase-03-procedures-chunking.md)–[05](phase-05-semantic-search.md) | Chunking, embeddings, semantic search |
| [06](phase-06-retrieval-injection.md)–[08](phase-08-context-recycling.md) | Retrieval injection, tokens and cost, context recycling |
| [09](phase-09-error-handling-fallback.md)–[10](phase-10-scalability-code-quality.md) | Error handling, fallbacks, code quality |
| [11](phase-11-embedding-cache.md) | Embedding cache (103s → 0.036s) |
| [12](phase-12-logging-and-metrics.md) | Structured logging and performance metrics |
| [13](phase-13-sessions-and-persistence.md) | Sessions, export/import, the emoji crash |
| [15](phase-15-tools-and-discovery.md) | Three tools, dynamic discovery, tool-call recovery |
| [16](phase-16-multistep-and-parallel-tools.md) | Multi-step chains, parallel execution |
| [18](phase-18-web-ui-and-rest-api.md) | Web UI, REST API, rate limiting, slash commands |
| [—](logging-and-testing.md) | Secrets out of git, conversation logging, the test suite |
