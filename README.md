# Chef Basil — a Chef & Recipe Assistant Agent

A command-line AI assistant with a chef persona ("Chef Basil"), grounded in a
small retrieval-augmented knowledge base of facts and recipes/techniques.
Chat runs on Groq (`llama-3.3-70b-versatile`); embeddings run locally via
Ollama (`bge-m3`).

This README summarizes the final architecture. For the step-by-step build
history (what was implemented in what order, and why), see [`docs/`](docs/)
— one markdown file per development phase.

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Install [Ollama](https://ollama.com) and pull the embeddings model:
   ```
   ollama pull bge-m3:latest
   ```
   Make sure Ollama is running (`ollama serve`, or the desktop app) before
   starting the assistant.
3. Get a Groq API key from https://console.groq.com/keys and paste it into
   `config.py` as `GROQ_API_KEY`. **Don't commit or share this file with a
   real key filled in.**
4. Run it:
   ```
   python main.py
   ```

## Architecture

### Two providers, one clean split

- **Chat**: `llm_client.py` talks to Groq's OpenAI-compatible chat
  completions API (`llama-3.3-70b-versatile`).
- **Embeddings**: `embeddings_client.py` talks to a local Ollama instance
  (`bge-m3`), used both to index the knowledge base and to embed each user
  question at query time.

Keeping these separate means embeddings (called far more often - once per
knowledge base chunk, once per question) cost nothing per call, while chat
uses a stronger, faster hosted model.

### Conversation flow (`agent.py`)

Each call to `Agent.process_message`:

1. Runs `Retriever.search()` against the user's message and refreshes the
   system prompt with whatever's relevant (`conversation_context.py`).
2. Sends the full history to Groq, with the registered tools attached.
3. If the model requests a tool call, runs it locally, feeds the result
   back, and asks Groq for the final answer.
4. Records token usage from every call and returns the reply.

Errors at any point (Groq unreachable, a tool raising an exception) are
caught and handled gracefully rather than crashing the conversation - see
`errors.py` and [`docs/phase-09-error-handling-fallback.md`](docs/phase-09-error-handling-fallback.md).

### Knowledge base (`knowledge/`)

Three distinct kinds of content:

| Type | Location | Loaded by | Chunked? | Retrieved? |
|---|---|---|---|---|
| Prompts (persona) | `knowledge/prompts/persona.md` | `prompt_loader.py` | No | No - always in the system prompt |
| Facts | `knowledge/facts/facts.json` | `FactsRegistry` | No (already atomic) | Yes |
| Procedures (recipes/techniques) | `knowledge/procedures/*.md` | `ProceduresRegistry` | Yes (`chunker.py`) | Yes |

`FactsRegistry` and `ProceduresRegistry` both subclass `KnowledgeRegistry`
(`knowledge/registry.py`) and produce entries in the same shape
(`{"id", "text", "metadata"}`), so everything downstream (embedding,
searching) works identically over either one.

### Retrieval pipeline

`bootstrap.py` builds both registries and embeds every entry at startup.
`Retriever` (`retriever.py`) merges Facts and Procedures into one pool,
ranks them against a question via `EmbeddingsClient.semantic_search`
(cosine similarity), and drops anything below `MIN_SIMILARITY_THRESHOLD`.
`ConversationContext.refresh_system_prompt` then injects the results into
the system message - replacing it in place each turn, never accumulating.

When nothing clears the relevance threshold (or Ollama is unreachable),
the system prompt gets an explicit note instructing the model to answer
from general knowledge and say so, rather than fabricating a "sourced"
answer.

### Cost and context management

- `token_tracker.py` accumulates prompt/completion tokens from every Groq
  call and estimates cumulative cost from a static pricing table in
  `config.py`.
- `ConversationContext.trim_if_needed()` drops the oldest whole
  conversation turns (never splitting a tool-call round) once the
  estimated history size exceeds `CONTEXT_TOKEN_LIMIT` - a sliding-window
  approach chosen over LLM-based summarization for simplicity and zero
  added cost/failure surface.

## Extending it

- **Add a tool**: create a new module in `tools/` following the pattern in
  `tools/lucky_number_tool.py` (a plain function + a `Tool(...)` instance),
  then add it to the list in `tools/tools.py`. Nothing else changes.
- **Add a fact**: add an entry to `knowledge/facts/facts.json` with a
  unique `id`, `category`, and `text`.
- **Add a recipe/procedure**: drop a new `.md` file into
  `knowledge/procedures/`, structured with `##` section headings
  (Ingredients, Steps, Tips, Storage, ...) - it gets picked up, chunked,
  and embedded automatically on the next run.

## Project structure

```
main.py                    CLI entry point
agent.py                   Turn orchestration (retrieval, LLM calls, tools, tracking)
conversation_context.py    Message history, dynamic system prompt, context recycling
llm_client.py               Groq chat client
embeddings_client.py       Ollama embeddings client, cosine similarity, semantic search
retriever.py                Merges registries, ranks, applies relevance threshold
bootstrap.py                 Builds and embeds the knowledge base at startup
token_tracker.py             Token usage accumulation + cost estimation
errors.py                    Custom exceptions for external service failures
config.py                    All configuration (models, endpoints, thresholds, pricing)
tools/                        Tool definitions and registry
knowledge/
  prompts/persona.md          Chef Basil's persona
  facts/facts.json             Atomic facts
  procedures/*.md               Recipes/techniques
  registry.py                    KnowledgeRegistry, FactsRegistry, ProceduresRegistry
  chunker.py                      Heading-based markdown chunking
  prompt_loader.py                 Loads the persona file
docs/                          Phase-by-phase build history (one .md per phase)
```
