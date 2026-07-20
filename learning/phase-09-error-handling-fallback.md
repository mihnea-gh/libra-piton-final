# Phase 9 — Robust Error Handling & Fallback Strategy

## Goal

Everything built so far (Phases 1-8) assumed the happy path: Groq responds, Ollama responds, every knowledge base file exists and parses. This phase hardens all of it against the real ways those assumptions break — network failures, bad API keys, rate limits, missing files — and defines exactly what the assistant does instead of crashing.

## `errors.py` (new) — two custom exceptions

```python
class LLMUnavailableError(Exception): ...
class EmbeddingsUnavailableError(Exception): ...
```

Every low-level failure (a timeout, a connection refusal, a 401, a 500) gets normalized into one of these two exceptions before it ever reaches calling code. This means `Agent` and `Retriever` only ever need to catch one meaningful, specific exception type each — they don't need to know or care whether the underlying cause was a DNS failure, a timeout, or an HTTP 503.

## `llm_client.py` — turning HTTP failures into `LLMUnavailableError`

```python
try:
    response = requests.post(GROQ_CHAT_ENDPOINT, json=payload, headers=headers, timeout=30)
except requests.exceptions.Timeout as exc:
    raise LLMUnavailableError("Groq API request timed out.") from exc
except requests.exceptions.ConnectionError as exc:
    raise LLMUnavailableError("Could not connect to the Groq API.") from exc

if response.status_code == 401:
    raise LLMUnavailableError("Groq API rejected the request: invalid or missing API key.")
if response.status_code == 429:
    raise LLMUnavailableError("Groq API rate limit exceeded.")
if response.status_code >= 500:
    raise LLMUnavailableError(f"Groq API server error (status {response.status_code}).")
```

A `timeout=30` was also added — without one, `requests` will wait indefinitely if Groq's servers hang, which would freeze the whole CLI with no way to recover. The specific status-code checks (401/429/5xx) exist because these are the Groq-specific failure modes worth naming individually: a bad key, being rate-limited, and a Groq-side outage are three different problems a user or the person debugging this might want to tell apart, even though the app's *behavior* in response to all three (Phase 9's fallback) ends up the same.

`embeddings_client.py` got the identical treatment for Ollama, raising `EmbeddingsUnavailableError` instead, with a message hinting that Ollama itself might not be running (`is it running (\`ollama serve\`)?`) since that's the single most likely cause during development.

## `knowledge/registry.py` — a missing/broken file shouldn't take down the whole app

```python
try:
    with open(self.facts_path, "r", encoding="utf-8") as f:
        facts = json.load(f)
except (OSError, json.JSONDecodeError) as exc:
    logger.warning("Could not load facts from %s: %s", self.facts_path, exc)
    self.entries = []
    return self.entries
```

If `facts.json` is missing or has a syntax error, `FactsRegistry` now logs a warning and returns an empty list rather than raising — the app still starts, just without facts (procedures and the persona still work fine). `ProceduresRegistry` applies the same idea per-file: if one recipe file is unreadable, that one file is skipped (with a warning) and the rest of the directory still loads normally. This matters for "Scalability & Extensibility" too — a student adding a tenth recipe file with a typo in its filename/permissions shouldn't be able to break every other recipe along with it.

## The two fallback scenarios

### (a) The LLM call itself fails

```python
try:
    response = self.llm_client.generate_response(...)
except LLMUnavailableError as exc:
    logger.error("LLM call failed: %s", exc)
    self.context.add_message({"role": "assistant", "content": FALLBACK_LLM_ERROR})
    return FALLBACK_LLM_ERROR
```

`Agent.process_message` wraps *both* `generate_response` call sites (the initial call, and the follow-up call after a tool result) in this pattern. `FALLBACK_LLM_ERROR` (in `config.py`) is written in Chef Basil's own voice ("my kitchen line to the recipe brain seems to be down right now...") rather than a generic error string — the persona stays consistent even when things go wrong. The real exception is logged via `logging.error` for whoever is debugging, but the user never sees a raw stack trace. The fallback message is also recorded into conversation history (as an assistant message) so the next turn's history stays coherent, rather than leaving a dangling user message with no reply.

A misbehaving *tool* gets the same treatment at a smaller scale: `_handle_tool_calls` now wraps `tool.callback(**arguments)` in a try/except, so one broken tool reports its own failure back to the model as a normal tool result instead of crashing the entire turn.

### (b) Retrieval finds nothing relevant (or can't run at all)

This has two triggers that both get treated identically:

- A genuinely low-confidence search (every candidate scored below `MIN_SIMILARITY_THRESHOLD`) — this could already happen since Phase 6.
- Ollama being completely unreachable — new in this phase:

```python
try:
    ranked = self.embeddings_client.semantic_search(user_question, entries, top_k=top_k)
except EmbeddingsUnavailableError as exc:
    logger.warning("Retrieval unavailable, continuing without it: %s", exc)
    return []
```

`Retriever.search()` now catches `EmbeddingsUnavailableError` and returns `[]` — exactly the same shape as "searched and found nothing good enough." This means `Agent` and `ConversationContext` don't need a separate code path for "embeddings service is down" at all; it's already handled by whatever handles "nothing relevant was found."

That in turn is where `conversation_context.py` got a real upgrade this phase — previously, an empty `retrieved_entries` list just meant "add nothing extra to the system prompt," relying implicitly on the persona's existing honesty instructions. Now `assemble_system_prompt` distinguishes **not searched yet** (`None`, only true before the first question) from **searched, found nothing** (`[]`):

```python
elif retrieved_entries is not None:
    content += (
        "\n\n## Relevant knowledge for this question\n"
        "No matching recipe or fact was found in the knowledge base "
        "for this question. Answer from general culinary knowledge, "
        "and be clear that this isn't coming from a specific stored "
        "recipe or fact."
    )
```

This is an explicit instruction, not just an absence of information — it tells the model directly not to fabricate a "sourced" answer when the knowledge base genuinely has nothing to offer, whether that's because the question is off-topic or because Ollama happened to be down at that moment.

## How it was tested

Six isolated checks, none requiring a live Groq/Ollama call except where the test is specifically about *not* being able to reach them:

1. `FactsRegistry` pointed at a nonexistent file → logs a warning, returns `[]`, doesn't crash.
2. `ProceduresRegistry` pointed at a nonexistent directory → same.
3. `LLMClient` pointed at an endpoint nothing is listening on → raises `LLMUnavailableError` with a clear message (confirmed via `requests.exceptions.ConnectionError` handling).
4. `Agent.process_message`, using that broken `LLMClient` → returns `FALLBACK_LLM_ERROR` verbatim instead of raising, and that exact message ends up as the last entry in conversation history.
5. `Retriever.search()`, using an `EmbeddingsClient` pointed at an unreachable endpoint → returns `[]` instead of raising.
6. `ConversationContext.refresh_system_prompt([])` → confirmed the system prompt now ends with the explicit "no matching recipe or fact was found" honesty note, not silence.

Then a full live CLI run (real Groq, real Ollama) to confirm none of this defensive code changed behavior on the happy path.

## What's next

Phase 10 is the capstone: a review pass across everything built in Phases 1-9, checking that the architecture genuinely supports adding new tools/facts/procedures without code changes, tidying up documentation, and writing a top-level README.
