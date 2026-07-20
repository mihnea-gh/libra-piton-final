# Phase 2 — Knowledge Base Skeleton (Prompts + Facts) & Dynamic System Prompt v1

## Goal

Give the agent an actual personality (before this phase, `SYSTEM_PROMPT` was just `""` — the model had no persona at all) and lay the foundation of the knowledge base: three distinct kinds of content (**Prompts**, **Facts**, **Procedures**), plus a **registry** layer that turns raw files into something queryable.

## The three kinds of knowledge base content

The lab checklist asks for a Knowledge Base with "Prompts, Facts, Procedures" as separate categories. They are genuinely different in how they're used, not just different folders:

| Type | What it is | How it's used | Chunked? | Embedded/retrieved? |
|---|---|---|---|---|
| **Prompts** | Static persona/instruction text (`knowledge/prompts/persona.md`) | Loaded once, becomes part of the system message directly | No | No |
| **Facts** | Short, atomic true statements (`knowledge/facts/facts.json`) | Ranked by relevance and injected into context when relevant | No (already atomic) | Yes (Phase 4/5/6) |
| **Procedures** | Longer documents — recipes, techniques (`knowledge/procedures/*.md`) | Split into smaller pieces, ranked, and injected when relevant | Yes (Phase 3) | Yes (Phase 4/5/6) |

Prompts are fundamentally different from the other two: they're not retrieved based on the user's question, they're just always there, shaping how the assistant behaves. Facts and Procedures *will* be searched semantically — Facts don't need chunking because each one is already a single self-contained sentence; Procedures do need chunking because a full recipe is too long and heterogeneous to treat as one retrievable unit (more on that in Phase 3).

## What changed and why

### 1. `knowledge/prompts/persona.md` (new)

The **Chef Basil** persona: tone/voice guidance, what topics it helps with, and explicit boundaries (not a doctor, admits when it doesn't know something, doesn't invent facts). Writing boundaries directly into the persona is what makes the later "Fallback Strategy" phase (Phase 9) feel natural instead of bolted-on — the persona already promises honesty when it doesn't know something.

### 2. `knowledge/facts/facts.json` (new)

12 atomic chef facts across four categories: `temperature` (safe cooking temps), `conversion` (cup-to-gram, Fahrenheit-to-Celsius), `substitution` (buttermilk, egg, herbs), and `storage`/`technique`. Each fact has a stable `id` (`fact-001`, ...) so it can be referenced/cited later without depending on array position.

### 3. `knowledge/registry.py` (new) — the registry pattern

This is the piece that answers "how is a *registry* different from the *knowledge base files themselves*?":

- The **files** under `knowledge/` (`facts.json`, the `.md` procedure files) are the human-editable source of truth — someone edits them directly to add a new fact or recipe.
- A **registry** is an in-memory object built at startup by reading those files, that exposes a uniform interface regardless of the source format: `load()` populates `self.entries`, and every entry — whether it came from a JSON fact or (later) a markdown chunk — has the same shape: `{"id", "text", "metadata"}`. This uniformity is what lets Phase 5's semantic search work identically over Facts and Procedures without caring which one it's looking at.

`KnowledgeRegistry` is the abstract base (`load()` must be implemented by subclasses, `all_entries()` and `build_embeddings()` are shared). `FactsRegistry.load()` is fully implemented — it reads `facts.json` and produces one entry per fact, tagging each with `metadata.type = "fact"` and its category. `ProceduresRegistry.load()` is a stub for now (`self.entries = []`) — it becomes real in Phase 3 once the chunker exists. `build_embeddings()` is also here already (iterates entries, calls the embeddings client) even though nothing calls it yet — that's Phase 4.

### 4. `knowledge/prompt_loader.py` (new)

A tiny loader (`load_persona()`) that reads `persona.md` off disk. It's deliberately a separate module from `registry.py`, not a third registry subclass — prompts don't go through the load → chunk → embed → search pipeline the other two do, so forcing them into the same class hierarchy would be a false abstraction.

### 5. `conversation_context.py` — dynamic system prompt v1

`assemble_system_prompt()` used to return a fixed empty string from `config.SYSTEM_PROMPT`. Now it calls `load_persona()` and is written as a **method**, not inlined into `__init__`, specifically so it can be called again later. Right now it only takes `self.persona` into account, so "dynamic" here just means "assembled from a file via a function" rather than "hardcoded". The real dynamism — folding in retrieved facts/procedure chunks relevant to *this specific* user message — arrives in Phase 6, once semantic search exists to decide what's relevant.

### 6. Cleanup

- Removed the dead `SYSTEM_PROMPT = ""` constant from `config.py` — nothing reads it anymore.
- Deleted `knowledge/procedures/emplayee_handbook.md`, a leftover fictional corporate-handbook fixture from an earlier, unrelated lab exercise. Keeping it around would have let the retriever (once built) surface "how to reset your password" next to chicken recipes.
- Added placeholder procedure files (`roast_chicken.md`, `knife_skills.md`, `mother_sauces.md`) — one-line stand-ins, fleshed out into full multi-section recipes in Phase 3 where they become the actual chunking material.

## How it was tested

```python
from conversation_context import ConversationContext
ctx = ConversationContext()
print(ctx.get_history()[0])
```

confirmed the system message now contains the full Chef Basil persona text instead of an empty string.

Then a full CLI run:

```
You: How should I safely cook chicken?
AI: My friend, let's get cracking on cooking chicken safely. ...
    Cook your chicken to an internal temperature of at least 165°F (74°C)...
```

The persona's voice comes through clearly, and — even without retrieval wired up yet (that's Phase 6) — the model's own general knowledge happens to already match `fact-001` in `facts.json` (165°F/74°C for poultry). Once retrieval lands, that fact will be *injected* rather than *coincidentally recalled*, which matters for less common facts the model might get wrong on its own (e.g. the buttermilk substitution ratio).

## What's next

Phase 3 builds the chunker and completes `ProceduresRegistry`, turning the placeholder recipe files into real, multi-section chef procedures split into retrievable chunks.
