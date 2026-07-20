# Phase 3 — Procedures Registry & Chunking

## Goal

Turn the placeholder recipe files from Phase 2 into real, multi-section chef procedures, and build the **chunker** that splits them into small, retrievable pieces. Complete `ProceduresRegistry`, which was a stub returning `[]` until now.

## Why chunk at all?

A whole recipe file — ingredients, steps, tips, and storage notes all together — is too big and too mixed to be a good *retrieval unit*. If someone asks "how long should I rest roast chicken?", we want to retrieve just the Tips section, not the entire recipe (ingredients list included) as one blob. Chunking splits each document into pieces small and focused enough that semantic search (Phase 5) can find the *specific* part that answers a specific question.

## Chunking strategy: heading-based, not fixed-size

There are two common approaches to chunking:

1. **Fixed-size with overlap** — cut the text every N characters, with a sliding overlap window (e.g. 800 chars, 100 char overlap) so no chunk boundary cuts a sentence in half. This is the "textbook" approach and works on any text regardless of structure, but the chunk size and overlap are tuning knobs that need experimentation to get right, and a chunk can end up spanning parts of two unrelated sections.
2. **Structure-based** (what this project uses) — split on the document's own headings, since the author already organized the content into meaningful pieces (Ingredients / Steps / Tips / Storage). Each chunk is then one coherent, human-meaningful part of a recipe.

For markdown recipes with clear `##` section headings, structure-based chunking is both simpler to implement *and* produces better retrieval units — no tuning required, and every chunk is something a human would recognize as "one part of the recipe" on its own.

## How `knowledge/chunker.py` works

`chunk_markdown(text, source_id)`:

1. **`_split_into_sections`** walks the file line by line. A line starting with `# ` (one hash) is captured as the document `title` (e.g. "Roast Chicken"). Lines starting with `## ` (two hashes) start a new section; everything until the next `## ` heading is that section's body. This produces a list of `(heading, body)` pairs, e.g. `("Ingredients", "- 1 whole chicken\n...")`.
2. **Soft length cap**: if a section's body is longer than `MAX_CHUNK_CHARS` (800), it gets split further by `_split_into_paragraphs` (splitting on blank lines) and re-grouped by `_group_paragraphs`, which greedily packs consecutive paragraphs together until adding the next one would exceed the cap. None of the current recipe sections are actually long enough to trigger this path yet — it exists so the chunker doesn't silently produce one giant unsplittable chunk if a future recipe has a very long "Steps" section.
3. Each final chunk is prefixed with a **heading label** (`"Roast Chicken - Steps"`) before the actual text. This matters for embeddings: the embedding model sees the label as part of the text, so a chunk about oven temperatures still carries the context "this is from the Roast Chicken recipe, Steps section" even once it's floating around detached from its original document.
4. Chunks are returned as dicts already shaped like registry entries: `{"id": "roast_chicken#1", "text": "...", "metadata": {"source_file": "roast_chicken", "heading": "Steps"}}`. The `#N` suffix on the id makes each chunk uniquely addressable even though many chunks share the same source file.

One rough edge found and fixed during testing: `mother_sauces.md` has an introductory paragraph before its first `##` heading (a preamble with no heading of its own). The initial version rendered its label as `"Mother Sauces - None"` — obviously wrong. Fixed so that when a section has no heading, the label falls back to just the document title.

## `ProceduresRegistry.load()` — now complete

```python
for filename in sorted(os.listdir(self.procedures_dir)):
    if not filename.endswith(".md"):
        continue
    text = open(path).read()
    source_id = os.path.splitext(filename)[0]
    for chunk in chunk_markdown(text, source_id):
        chunk["metadata"]["type"] = "procedure"
        self.entries.append(chunk)
```

Every `.md` file in `knowledge/procedures/` gets read, chunked, and each chunk becomes one registry entry, tagged `metadata.type = "procedure"` (mirroring how `FactsRegistry` tags its entries `type = "fact"`). This tag is what will let the retriever later distinguish "this came from a recipe" vs. "this is a standalone fact" if that ever matters, without needing two different code paths.

## The three procedure files, fleshed out

- **`roast_chicken.md`** — Ingredients, Steps (8 numbered steps with temperatures), Tips, Storage. 4 chunks.
- **`knife_skills.md`** — Basic Grip, The Claw, Common Cuts (julienne/brunoise/chiffonade), Maintenance. 4 chunks.
- **`mother_sauces.md`** — an intro paragraph plus Béchamel, Velouté, Espagnole, Tomato Sauce, Hollandaise. 6 chunks.

14 procedure chunks total, plus the 12 facts from Phase 2 — 26 retrievable entries once embeddings and search are wired up.

## How it was tested

```python
from knowledge.registry import ProceduresRegistry, FactsRegistry
entries = ProceduresRegistry().load()
print(len(entries))   # 14
print(len(FactsRegistry().load()))  # 12
```

Printed every chunk's `id`, `metadata`, and the start of its text to eyeball that section boundaries landed in sensible places (confirmed 4 + 4 + 6 = 14, correct `source_file`/`heading` metadata, and the mother_sauces fix). Also re-ran the full CLI (`How should I safely cook chicken?` / `What's a julienne cut?`) to confirm nothing regressed — the chunker and registry don't affect the live chat path at all yet, since nothing calls `ProceduresRegistry` from `main.py` or `agent.py` until Phase 4/6.

## What's next

Phase 4 actually calls `build_embeddings()` on both registries at startup, turning these 26 text entries into vectors that Phase 5's semantic search can compare against.
