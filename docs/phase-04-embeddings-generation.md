# Phase 4 — Embeddings Generation for Registries

## Goal

Turn the 26 text entries sitting in `FactsRegistry` and `ProceduresRegistry` (12 facts + 14 procedure chunks) into **embedding vectors** — numeric representations that capture meaning, which Phase 5's semantic search will compare against a user's question.

## What an embedding is, briefly

An embedding is a list of floating-point numbers (a vector) produced by a model that's been trained so that texts with similar *meaning* end up with vectors that are numerically close together, regardless of the exact words used. This is what lets semantic search find "what's a safe temperature for chicken?" as relevant to a fact about "74°C (165°F)" even though the words barely overlap — a plain keyword search would miss that connection, but the embeddings will be close in vector space because both are *about* the same thing.

`bge-m3`, running locally via Ollama, produces a 1024-dimensional vector for any text handed to it.

## What changed and why

### 1. `KnowledgeRegistry.build_embeddings()` (already added in Phase 2, used for the first time now)

```python
def build_embeddings(self, embeddings_client):
    for entry in self.entries:
        entry["embedding"] = embeddings_client.get_embedding(entry["text"])
```

This was written back in Phase 2 as part of the base class, but nothing called it until now. It iterates every entry (regardless of whether it came from `FactsRegistry` or `ProceduresRegistry` — the base class doesn't care) and attaches an `"embedding"` key holding the vector for that entry's `"text"`.

### 2. `bootstrap.py` (new)

```python
def build_knowledge_base():
    embeddings_client = EmbeddingsClient()

    facts_registry = FactsRegistry()
    facts_registry.load()
    facts_registry.build_embeddings(embeddings_client)

    procedures_registry = ProceduresRegistry()
    procedures_registry.load()
    procedures_registry.build_embeddings(embeddings_client)

    return facts_registry, procedures_registry
```

This is the "wiring" step: create one shared `EmbeddingsClient`, then for each registry, `load()` (read files from disk → text entries) followed by `build_embeddings()` (text entries → text + vector entries). It's a separate module rather than logic stuffed into `main.py` because "assemble the knowledge base" is a distinct concern from "run the CLI loop" — this also means a future test script, or a future web/API backend (an optional enhancement, not built yet), could reuse `build_knowledge_base()` without touching `main.py` at all.

### 3. `main.py` — call it at startup

```python
print("Loading knowledge base...")
facts_registry, procedures_registry = build_knowledge_base()
print(f"Knowledge base ready: {len(facts_registry.all_entries())} facts, "
      f"{len(procedures_registry.all_entries())} procedure chunks embedded.")
```

Note that `facts_registry`/`procedures_registry` aren't passed into `Agent` yet — the `Agent` still runs exactly as it did in Phase 3. That's deliberate: Phase 6 introduces a `Retriever` class that will own these registries and do the actual searching, so passing them straight into `Agent` now would just mean ripping that plumbing back out in two phases. For now, this phase is only about proving the embeddings pipeline itself works, end to end, independent of how it'll eventually be consumed.

### 4. In-memory only, rebuilt every run — on purpose (for now)

Every time `main.py` starts, all 26 entries get re-embedded from scratch — nothing is cached to disk. For this project, that's an acceptable and simple choice: Ollama embeddings run locally and cost nothing per call (unlike the Groq chat calls), so re-computing them on every run doesn't cost money the way re-sending the same tokens to a paid chat API would. An **embedding cache** (store vectors keyed by a hash of their text, skip recomputation if unchanged) is a reasonable future improvement — it's on the "optional enhancements" list we set aside — but it isn't needed for the mandatory checklist, and skipping it keeps this phase's code simple and easy to follow.

## How it was tested

```python
from bootstrap import build_knowledge_base
facts, procedures = build_knowledge_base()
print(len(facts.all_entries()), 'facts;', len(procedures.all_entries()), 'procedure chunks')
e = facts.all_entries()[0]
print('embedding len:', len(e['embedding']))
```

Output:

```
built in 155.0s
12 facts; 14 procedure chunks
sample fact id: fact-001
embedding len: 1024
embedding sample: [0.029010551, 0.008500733, -0.044580307, 0.029101199, -0.027881436]
```

Confirms: both registries still load the expected counts (12 + 14), and every entry now has a 1024-dimensional embedding vector attached. The 155 seconds is almost entirely Ollama loading the `bge-m3` model into memory for the first time in this process — the actual per-text embedding calls that follow are fast; a second run while Ollama still has the model warm in memory is much quicker.

Also re-ran the full CLI end-to-end (`main.py`) to confirm the new "Loading knowledge base..." startup step doesn't interfere with the existing chat flow — the assistant still responds normally, it just now takes a few seconds longer to start up.

## What's next

Phase 5 implements `EmbeddingsClient.semantic_search` — the piece that actually compares a user's question's embedding against these 26 stored vectors and ranks them by similarity.
