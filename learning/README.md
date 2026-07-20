# Learning material

> **This folder is optional and safe to delete.**
>
> Nothing in the application reads it — no Python file imports it, no page
> links to it, and no test touches it. Deleting `learning/` leaves a working
> project with a complete `README.md`. The only trace is one paragraph in the
> root README describing this folder, which can be removed with it.

Contents:

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — how every file and subsystem works,
  with diagrams. Start here if you want to understand the finished system.
- The phase documents below — how it got built, in order.

---

## Build history

One document per development phase, in the order things were actually built.
Each explains **what changed, why that approach, what broke, and how it was
verified** — including the mistakes, because those are usually where the
learning is.

## How to use these

| If you want… | Read |
|---|---|
| How the finished system works | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| How to install and run it | [`../README.md`](../README.md) |
| *Why* something is built the way it is | these files |

**These are a historical log, not current documentation.** Each describes the
project as it stood at that point. Later phases changed some of it — where
that happens, the affected section carries a `> **Superseded.**` note pointing
at what replaced it. Nothing has been quietly rewritten, because "we tried X,
it broke like this, so now we do Y" is more useful than pretending Y was
obvious from the start.

## The phases

| # | Document | What it covers |
|---|---|---|
| 01 | [Groq migration](phase-01-groq-migration.md) | Splitting chat (Groq) from embeddings (Ollama) |
| 02 | [Knowledge base skeleton](phase-02-knowledge-base-skeleton.md) | Prompts / facts / procedures; the registry pattern |
| 03 | [Procedures & chunking](phase-03-procedures-chunking.md) | Splitting long documents into retrievable pieces |
| 04 | [Embeddings generation](phase-04-embeddings-generation.md) | Turning text into vectors |
| 05 | [Semantic search](phase-05-semantic-search.md) | Cosine similarity and ranking |
| 06 | [Retrieval injection](phase-06-retrieval-injection.md) | Putting retrieved knowledge into the prompt |
| 07 | [Token tracking & cost](phase-07-token-tracking-cost.md) | Counting tokens, estimating cost |
| 08 | [Context recycling](phase-08-context-recycling.md) | Dropping old turns before the budget runs out |
| 09 | [Error handling & fallback](phase-09-error-handling-fallback.md) | What happens when things fail |
| 10 | [Scalability & code quality](phase-10-scalability-code-quality.md) | Review pass; proving the extension points work |
| 11 | [Embedding cache](phase-11-embedding-cache.md) | 103s → 0.036s startup; content-addressed caching |
| 12 | [Logging & metrics](phase-12-logging-and-metrics.md) | Structured JSON logs; finding the real bottleneck |
| 13 | [Sessions & persistence](phase-13-sessions-and-persistence.md) | Saving conversations; export/import; an emoji crash |
| 15 | [Tools & discovery](phase-15-tools-and-discovery.md) | Three new tools; automatic discovery; repairing malformed tool calls |
| 16 | [Multi-step & parallel tools](phase-16-multistep-and-parallel-tools.md) | The agent loop; concurrency; a knowledge base bug |
| 18 | [Web UI & REST API](phase-18-web-ui-and-rest-api.md) | HTTP backend, browser UI, rate limiting |
| — | [Logging & testing](logging-and-testing.md) | Secrets out of git, conversation logging, the test suite |

### Why 14 and 17 are missing

Not lost — never written.

- **14** was going to be a coloured terminal UI. Skipped as not worth the effort.
- **17** was chunk overlap and retrieval-threshold tuning. **Still unimplemented** —
  `MIN_SIMILARITY_THRESHOLD = 0.5` is currently a value chosen by intuition
  rather than measurement. It is the main outstanding piece of work.

## The recurring themes

Reading these in order, a few ideas keep coming back. They're the transferable
part:

**Measure before optimising.** Phase 12 assumed the LLM call was the slow part.
It was retrieval, by 3x — and the fix was in a place intuition would never have
looked.

**Degrade, don't crash.** Every external dependency fails eventually. Ollama
down, Groq rate limited, a tool raising, a malformed file — each has a defined
behaviour that keeps the conversation alive.

**Tell the model when the model is wrong.** Tool errors are fed back as tool
results, not raised. The model is the only thing that can correct its own bad
call.

**Guard every boundary you don't control.** A filesystem interprets `..`
(phase 13). A browser interprets `<` (phase 18). A terminal can't encode an
emoji (phase 13). Ask what the far side will do with the bytes.

**Persist only what can't be regenerated.** The system prompt is rebuilt every
turn, so saving it would resurrect stale state (phase 13).

**The bugs found by using it were never the bugs found by testing it.** The
tests exercised what was built; using it exercised what was expected. Almost
every usability problem lived in that gap.
