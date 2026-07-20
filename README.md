# Chef Basil — an AI Chef & Recipe Assistant

A conversational AI assistant with a chef persona, grounded in its own
knowledge base of recipes, techniques, and cooking facts, able to call Python
tools when a question needs exact computation.

Available as a **command-line app** and a **web app**, both sharing the same
engine and the same saved conversations.

- **Chat model:** Groq — `llama-3.3-70b-versatile` (cloud)
- **Embedding model:** Ollama — `bge-m3` (local, free)
- **Dependencies:** one (`requests`). Everything else is the Python standard library.

---

## Table of contents

1. [What it does](#what-it-does)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Running the application](#running-the-application)
5. [Usage examples](#usage-examples)
6. [Commands](#commands)
7. [Logging](#logging)
8. [Tests](#tests)
9. [Project structure](#project-structure)
10. [Configuration](#configuration)
11. [Extending it](#extending-it)
12. [Troubleshooting](#troubleshooting)
13. [Documentation](#documentation)

---

## What it does

**Retrieval-Augmented Generation (RAG).** Before answering, it searches a local
knowledge base — 12 facts and 14 recipe/technique chunks — using semantic
search, and injects only the relevant pieces into the prompt. If nothing is
relevant, it says so instead of inventing a source.

**Tool calling.** The model can invoke real Python functions and use their
results:

| Tool | Purpose |
|---|---|
| `convert_units` | Mass, volume and temperature conversions |
| `scale_recipe` | Rescale an ingredient list between serving counts |
| `search_knowledge_base` | Search the knowledge base with the model's own query |
| `lucky_number` | The original lab example tool |

**Multi-step reasoning.** Tools can be chained — *"look up the roast chicken
recipe, then scale it to 8 servings"* runs a search, then feeds those results
into the scaler. Independent tools in the same round run in parallel.

**Other features:** persistent conversations, export/import, token and cost
tracking, structured logging, performance metrics, an on-disk embedding cache,
automatic retries, and graceful fallbacks for every failure mode.

---

## Requirements

| | |
|---|---|
| **Python** | 3.10 or newer (developed on 3.14) |
| **Ollama** | Required, for local embeddings — <https://ollama.com> |
| **Groq API key** | Free at <https://console.groq.com/keys> |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mihnea-gh/agent_ai_home.git
cd agent_ai_home
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

> The file is hand-written rather than generated with `pip freeze`, which
> would dump every package in your environment — including ones this project
> never imports. The only runtime dependency is `requests`; `pytest` and
> `pytest-cov` are listed for the test suite.

### 3. Install Ollama and pull the embedding model

```bash
ollama pull bge-m3
```

Make sure Ollama is running before starting the app (`ollama serve`, or launch
the desktop application).

### 4. Set your Groq API key

The key is read from the `GROQ_API_KEY` environment variable. It is
deliberately **not** stored in any file in this repository, so it cannot be
committed by accident.

**Windows (PowerShell)**
```powershell
$env:GROQ_API_KEY = "gsk_your_key_here"
```

**Windows (permanent, new terminals only)**
```powershell
setx GROQ_API_KEY "gsk_your_key_here"
```

**macOS / Linux**
```bash
export GROQ_API_KEY="gsk_your_key_here"
```

If the key is missing, the application says so on startup and exits — it does
not fail later with a confusing HTTP error.

---

## Running the application

### Command-line interface

```bash
python main.py
```

### Web interface

```bash
python serve.py
```

Then open <http://127.0.0.1:8000>.

Both interfaces read and write the same `sessions/` directory, so a
conversation started in the browser can be continued in the terminal.

> **First run takes about 100 seconds** while the knowledge base is embedded.
> The vectors are cached to `.cache/`, so every run after that starts in
> well under a second.

---

## Usage examples

### Example 1 — a question answered from the knowledge base

```
You: How do I roast a chicken?

AI: Roasting a chicken is easier than you think. Preheat your oven to 220°C
(425°F), then pat the bird completely dry with paper towels — this is the
single biggest factor in getting crisp skin. Season generously inside and
out, stuff the cavity with lemon, garlic and thyme, and rub the skin with
olive oil. Roast 20 minutes at 220°C, then reduce to 190°C for another
50-60 minutes.

[session tokens - prompt: 869, completion: 112, total: 981 | est. cost: $0.0006]
```

### Example 2 — tool calling

```
You: Convert 350F to celsius and 2 cups to ml.

AI: 176.67°C and approximately 473 ml.
```

Both conversions ran as parallel tool calls, not as model arithmetic — so
they're exact and reproducible.

### Example 3 — multi-step tool chaining

```
You: Search your knowledge base for the roast chicken ingredients,
     then scale them for 8 servings.

AI: Here's the ingredient list for roast chicken, scaled for 8 servings:
- 2 whole chickens (about 3.6 kg / 8 lb)
- 4 tablespoons olive oil
- 2 lemons, halved
- 8 garlic cloves, smashed
- A small bunch of fresh thyme
- Salt and freshly ground black pepper

Note that seasoning, and especially cooking times and pan sizes, don't
scale linearly - adjust by taste and check doneness.
```

Round 1 searched the knowledge base; round 2 scaled the ingredients that
search returned.

### Example 4 — honest fallback when nothing is relevant

```
You: Who won the World Cup?

AI: I couldn't find anything about that in my knowledge base - I'm a chef,
not a sports commentator. If you'd like to talk about what to cook while
watching the match, I'm your man.
```

Nothing scored above the relevance threshold, so the model was explicitly told
to answer from general knowledge and say so, rather than presenting unrelated
recipe chunks as a source.

### Example 5 — session persistence

```
You: Remember: I am allergic to dairy.
AI: Noted - you're dairy-free, I'll keep that in mind.

You: /exit
Session saved as 20260720-223449.
```

```
$ python main.py
You: /open 20260720-223449
Switched to session 'Remember: I am allergic to dairy.' (2 messages).

You: What dietary restriction did I mention?
AI: You mentioned a dairy allergy, so I'll be suggesting dairy-free options.
```

### Example 6 — using the REST API directly

```bash
# create a conversation
curl -X POST http://127.0.0.1:8000/api/sessions

# send a message
curl -X POST -H "Content-Type: application/json" \
     -d '{"message":"How long should I rest a steak?"}' \
     http://127.0.0.1:8000/api/sessions/<id>/messages
```

---

## Commands

The same commands work in both the CLI and the web UI.

| Command | Description |
|---|---|
| `/help` | List all commands |
| `/stats` | Knowledge base size, cache hit rate, per-stage timings |
| `/tokens` | Token usage and estimated cost for this conversation |
| `/sessions` | List saved conversations |
| `/new` | Start a new conversation |
| `/open <id>` | Resume a saved conversation |
| `/delete <id>` | Delete a conversation |
| `/export` | Save the conversation as JSON |
| `/import` | Load a conversation from JSON |
| `/exit` | Save and quit (CLI only) |

Anything that isn't a command is sent to Chef Basil.

### REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web interface |
| `GET` | `/api/sessions` | List conversations |
| `POST` | `/api/sessions` | Create a conversation |
| `GET` | `/api/sessions/<id>` | Get a conversation with its messages |
| `DELETE` | `/api/sessions/<id>` | Delete a conversation |
| `POST` | `/api/sessions/<id>/messages` | Send a message, receive the reply |
| `GET` | `/api/sessions/<id>/export` | Export a conversation |
| `POST` | `/api/sessions/import` | Import a conversation |
| `GET` | `/api/stats` | Performance, cache, and knowledge base statistics |

---

## Logging

Logging is configured application-wide in [`observability.py`](observability.py)
and initialised at startup by both entry points.

Two destinations, deliberately at different levels:

| Destination | Level | Format | For |
|---|---|---|---|
| Console | `WARNING` | Plain text | A human watching, who shouldn't have the conversation buried in noise |
| `logs/agent.jsonl` | `INFO` | JSON Lines | Machine analysis after the fact |

### What is recorded

Every conversation can be fully reconstructed from the log:

| Event | Level | Recorded |
|---|---|---|
| `user_message` | `INFO` | Every question received from the user |
| `retrieval` | `INFO` | Which knowledge base chunks matched, and their scores |
| `llm_call` | `INFO` | Each model call, with token counts |
| `tool_call` | `INFO` | Every tool executed, with its arguments |
| `tool_result` | `INFO` | What the tool returned |
| `assistant_message` | `INFO` | Every answer given to the user |
| `stage_completed` | `INFO` | Duration of each stage |
| `tool_calls_recovered` | `WARNING` | The model emitted a malformed tool call that was repaired |
| `llm_retry` | `WARNING` | A request was retried after a rate limit or server error |
| `tool_failed` | `ERROR` | A tool raised an exception |
| `llm_unavailable` | `ERROR` | The model could not be reached |

All three required levels are used: `logger.info()`, `logger.warning()`,
`logger.error()`.

### Example log output

```
[INFO   ] user_message       user question: Convert 2 cups to ml
[INFO   ] retrieval          retrieved 2 entries
[INFO   ] tool_call          tool call: convert_units(value=2, from_unit='cup', to_unit='ml')
[INFO   ] tool_result        tool result: convert_units -> 2 cup = 473.18 ml
[INFO   ] assistant_message  assistant answer: That's 473.18 ml.
```

Each line in the file is a complete JSON object, so the log can be queried
rather than grepped:

```bash
python -c "import json; [print(json.loads(l)['message']) for l in open('logs/agent.jsonl', encoding='utf-8') if '\"user_message\"' in l]"
```

The console is quiet by default. To watch every step live, set
`LOG_CONSOLE_LEVEL = "INFO"` in [`config.py`](config.py).

---

## Tests

```bash
pip install pytest pytest-cov      # already in requirements.txt
python -m pytest
```

```
========================= 10 passed in 0.17s =========================
```

> Use `python -m pytest` rather than bare `pytest` — pip installs the
> `pytest` executable into a Scripts directory that is often not on `PATH`
> on Windows. `python -m pytest` always works.

### Coverage

```bash
python -m pytest --cov=. --cov-report=term
```

The test suite targets `EmbeddingsClient.cosine_similarity` — the calculation
behind every retrieval decision, and a pure function, so it can be tested
exhaustively without any network or files.

**`cosine_similarity` is at 100% coverage** (5 of 5 executable lines):

```bash
python -m pytest --cov=embeddings_client --cov-report=term-missing
```

The rest of `embeddings_client.py` (`get_embedding`, `semantic_search`) is not
covered, because those make live HTTP calls to Ollama.

### What is tested

| Scenario | Expected |
|---|---|
| Identical vectors | `1.0` |
| Different vectors | strictly between `0` and `1` |
| Orthogonal vectors | `0.0` |
| Opposite vectors | `-1.0` |
| Scaled vectors | unchanged score (magnitude is ignored) |
| Argument order swapped | same result (symmetry) |
| Negative components | handled correctly |
| Any input | result always within `[-1, 1]` |
| 1024-dimensional vectors | works at realistic scale |
| Hand-calculated case | `[3,4]·[4,3] = 0.96` |

---

## Project structure

```
.
├── main.py                     CLI entry point
├── serve.py                    Web entry point
├── agent.py                    Turn orchestration: retrieval, LLM, tools, loop
├── chat_service.py             Shared application service (used by both front ends)
├── conversation_context.py     Message history, dynamic system prompt, trimming
├── llm_client.py               Groq client: retries, timeouts, error mapping
├── embeddings_client.py        Ollama client, cosine similarity, semantic search
├── embedding_cache.py          On-disk vector cache
├── retriever.py                Ranking and relevance filtering
├── bootstrap.py                Builds and embeds the knowledge base at startup
├── session_store.py            Conversation persistence, export/import
├── token_tracker.py            Token accumulation and cost estimation
├── observability.py            Structured logging and performance metrics
├── tool_call_recovery.py       Repairs malformed tool calls from the model
├── errors.py                   Exception hierarchy
├── config.py                   All configuration
├── web_server.py               HTTP server and REST API
│
├── knowledge/                  ← the editable knowledge base
│   ├── prompts/persona.md         Chef Basil's personality
│   ├── facts/facts.json           Atomic facts
│   ├── procedures/*.md            Recipes and techniques
│   ├── registry.py                Loads files into searchable entries
│   ├── chunker.py                 Splits documents into chunks
│   └── prompt_loader.py           Loads the persona
│
├── tools/                      ← one file per tool, auto-discovered
│   ├── registry.py                Finds every tool automatically
│   ├── tool.py                    The Tool class
│   ├── unit_converter_tool.py
│   ├── recipe_scaler_tool.py
│   ├── kb_search_tool.py
│   └── lucky_number_tool.py
│
├── tests/
│   └── test_embeddings_client.py
│
├── web/index.html              The entire web UI
├── docs/                       Phase-by-phase build history
├── ARCHITECTURE.md             How everything works, in depth
├── requirements.txt
└── .gitignore
```

Generated at runtime and excluded from git — all safe to delete:
`sessions/`, `logs/`, `.cache/`.

---

## Configuration

All settings are in [`config.py`](config.py), each with a comment explaining
the choice.

| Setting | Default | Effect |
|---|---|---|
| `GROQ_MODEL_NAME` | `llama-3.3-70b-versatile` | Chat model |
| `EMBEDDINGS_MODEL` | `bge-m3:latest` | Embedding model |
| `RETRIEVAL_TOP_K` | `3` | Chunks retrieved per question |
| `MIN_SIMILARITY_THRESHOLD` | `0.5` | How relevant a chunk must be to be used |
| `CONTEXT_TOKEN_LIMIT` | `6000` | History budget before old turns are dropped |
| `MAX_TOOL_ITERATIONS` | `5` | Maximum tool rounds per message |
| `TOOL_PARALLEL_ENABLED` | `True` | Run independent tools concurrently |
| `LLM_MAX_RETRIES` | `2` | Retries on rate limits and server errors |
| `LOG_CONSOLE_LEVEL` | `"WARNING"` | Set to `"INFO"` to watch every step |
| `SERVER_PORT` | `8000` | Web server port |
| `SERVER_HOST` | `"127.0.0.1"` | **Leave as is** — the API has no authentication |

---

## Extending it

### Add a fact

Append to `knowledge/facts/facts.json`:

```json
{ "id": "f13", "category": "technique", "text": "Resting meat lets the juices redistribute." }
```

### Add a recipe

Drop a `.md` file into `knowledge/procedures/`, using `##` headings for
sections. It's chunked and embedded automatically on the next run — and thanks
to the cache, only the new content is embedded.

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

Restart. It appears in the `Tools loaded:` banner. **There is no list to
update** — tools are discovered automatically.

---

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `GROQ_API_KEY is not set` | Set the environment variable — see [Installation](#4-set-your-groq-api-key). |
| `Could not connect to Ollama` | Ollama isn't running. Start it with `ollama serve`. |
| First run hangs for ~100s | Normal: the knowledge base is being embedded. Cached afterwards. |
| "I've hit my usage limit" | Groq's free-tier rate limit. The message includes how long to wait. |
| `pytest` not found | Use `python -m pytest`. |
| Web UI shows an old version | Hard-refresh (`Ctrl+Shift+R`). |
| Port 8000 already in use | Change `SERVER_PORT` in `config.py`. |
| Answers ignore the knowledge base | Check `MIN_SIMILARITY_THRESHOLD`; `/stats` shows whether retrieval is working. |

---

## Documentation

| Document | Contents |
|---|---|
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | How every file and system works, with diagrams |
| **[docs/README.md](docs/README.md)** | Index of the build history, plus the recurring design themes |
| **[docs/](docs/)** | One file per phase, explaining decisions, bugs found, and how each piece was verified |

The phase documents are a *historical* log — they describe the project as it
stood at that point. Where a later phase changed something, the affected
section carries a `> **Superseded.**` note pointing at what replaced it.

---

## Security note

The Groq API key is read from an environment variable and is never written to
a file in this repository. If you fork or clone this project, do not paste a
key into `config.py` — anything committed to git can be recovered from the
history even after it is deleted, and keys pushed to GitHub are typically
found by automated scanners within minutes.

The web server binds to `127.0.0.1` only. It has no authentication, so
exposing it to a network would let anyone spend your API credit.
