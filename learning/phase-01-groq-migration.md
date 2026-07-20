# Phase 1 — Provider Migration: Groq Chat Client + Tool-Call Fix

## Goal

Before this phase, the agent talked to a **local Ollama** model (`qwen3:8b`) for chat. From now on, chat goes through **Groq's cloud API** running `llama-3.3-70b-versatile`, while embeddings stay on local Ollama (`bge-m3:latest`). This phase makes that swap with the smallest possible diff — no new features, no error handling yet (that's Phase 9) — just "same behavior, new provider," so it's easy to see exactly what changes when you switch chat backends.

## Why two providers?

- **Chat** needs a strong model and low latency for a good conversational experience — Groq's hosted Llama 70B is fast and doesn't require local hardware capable of running a 70B model.
- **Embeddings** are cheap to compute, called very frequently (once per knowledge base chunk, plus once per user question), and don't need frontier reasoning quality — running them locally via Ollama means indexing the knowledge base costs nothing and can be re-run as often as you like.

This split will later satisfy one of the optional "Model Orchestration" enhancements (Dedicated Embedding Model + Chat Model) essentially for free, just by virtue of this architecture.

## What changed and why

### 1. `config.py` — new Groq settings

```python
GROQ_API_KEY = "..."
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_CHAT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
```

> **Superseded.** Storing the key literally in `config.py` was a mistake, and
> it later cost a real key: `config.py` is tracked by git, so the key was
> committed and pushed to a public repository. It is now read from the
> `GROQ_API_KEY` environment variable instead —
> `GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")`. **Never put a secret in
> a file that git tracks.** See [README.md](../README.md#4-set-your-groq-api-key).

The old `MODEL_NAME`/`MODEL_ENDPOINT` (which pointed at Ollama's `/api/chat`) are gone. `EMBEDDINGS_MODEL`/`EMBEDDINGS_ENDPOINT` are untouched — they still point at Ollama. Naming them `GROQ_*` vs `EMBEDDINGS_*` makes it visually obvious, anywhere in the codebase, which provider a given call is hitting.

### 2. `llm_client.py` — talking to a different API shape

Groq exposes an **OpenAI-compatible** chat completions API. Two concrete differences from Ollama's `/api/chat`:

- **Auth**: Groq requires an `Authorization: Bearer <key>` header. Ollama (running locally) needed no auth at all.
- **No `stream` key needed**: Ollama's payload included `"stream": False` to get a single JSON blob back instead of a token stream. Groq defaults to non-streaming unless you explicitly ask for `"stream": true`, so that key was dropped.
- **`tool_choice`**: when tools are attached, Groq expects an explicit `"tool_choice": "auto"` so the model knows it's allowed (not forced) to call a tool.

The actual `Tool` → JSON-schema conversion (`_tool_to_dict`) didn't need to change — both providers use the same OpenAI-style function-calling schema (`{"type": "function", "function": {"name", "description", "parameters"}}`). That schema is a de-facto standard now, which is why the same `Tool` objects work unmodified across providers.

### 3. `agent.py` — two bugs that only show up with Groq

**Bug A — response shape.** Ollama's `/api/chat` returns the assistant's message directly at the top level: `response["message"]`. Groq's OpenAI-compatible API nests it one level deeper, inside a `choices` array (because the API is designed to support returning multiple candidate completions): `response["choices"][0]["message"]`. Both call sites in `process_message` were updated to match.

**Bug B — tool arguments were a dict, now they're a string.** This is the subtler one. When the model decides to call a tool, it returns something like:

```json
{"function": {"name": "lucky_number", "arguments": "{\"birth_date\": \"15031995\"}"}}
```

Notice `arguments` is a **JSON-encoded string**, not a JSON object — this is true of the OpenAI-style tool-calling format in general (it's how Groq behaves, and how the original Ollama response apparently didn't, since the old code did `tool.callback(**arguments)` directly on it as if it were already a dict). Calling `**arguments` on a raw string would throw a `TypeError` (you can't unpack a string like a dict). The fix:

```python
arguments = json.loads(tc["function"]["arguments"])
```

parses the string into an actual dict *before* it gets unpacked into the tool's callback as keyword arguments.

### 4. `requirements.txt` — new file

Just `requests` — the only external dependency the project has so far (both `llm_client.py` and `embeddings_client.py` use it for HTTP calls). Installed with `py -m pip install -r requirements.txt`.

## How it was tested

Ran the CLI with a scripted input that should trigger the `lucky_number` tool:

```
You: What's my lucky number if I was born 15031995?
AI: Your lucky number is 57
```

This exercises the full round trip: user message → Groq call with tools attached → Groq requests a tool call → `json.loads` parses the arguments → `lucky_number_tool.callback` runs locally → result sent back to Groq as a `role: tool` message → Groq produces the final natural-language answer. Confirms both bug fixes (response shape + argument parsing) work correctly, end to end, against the real Groq API.

## What's next

Phase 2 gives the agent an actual chef persona (right now `SYSTEM_PROMPT` is still just `""`) and starts building the knowledge base: a `Facts` registry plus the file structure for prompts and procedures.
