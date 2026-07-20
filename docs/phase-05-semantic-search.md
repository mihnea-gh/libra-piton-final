# Phase 5 — Semantic Search

## Goal

Implement `EmbeddingsClient.semantic_search`, which was a `# TODO` stub since the very first version of this skeleton. This is the piece that takes a user's question, compares it against every embedded knowledge base entry, and returns the most relevant ones.

## How it works

```python
def semantic_search(self, user_question, entries, top_k=3):
    question_embedding = self.get_embedding(user_question)

    scored_entries = [
        {**entry, "score": self.cosine_similarity(question_embedding, entry["embedding"])}
        for entry in entries
    ]
    scored_entries.sort(key=lambda entry: entry["score"], reverse=True)

    return scored_entries[:top_k]
```

Three steps:

1. **Embed the question** using the same `bge-m3` model (via `get_embedding`) that embedded every knowledge base entry back in Phase 4. Comparing vectors only makes sense if both sides came from the same embedding model — mixing embedding models would produce numbers that aren't comparable to each other.
2. **Score every entry** against the question using `cosine_similarity`, which was already implemented from the start of this project (it measures how "aligned" two vectors are, from -1 to 1, with values closer to 1 meaning more semantically similar).
3. **Sort and truncate** to the top `top_k` (default 3) highest-scoring entries.

## Design choice: generic over Facts and Procedures

`semantic_search` takes a plain `entries` list — it has no idea whether an entry came from `FactsRegistry` or `ProceduresRegistry`. This works because both registries produce entries in the same shape (`{"id", "text", "metadata", "embedding"}`), a uniformity that was set up deliberately back in Phase 2. The caller decides what to search — e.g. facts alone, procedures alone, or both merged together — and `semantic_search` just ranks whatever list it's handed.

## Design choice: no relevance threshold here

Note that this method returns exactly `top_k` results, always — even if none of them are actually relevant to the question (e.g. asking about knife sharpening might still return *something* with a low score, just because it's the "least irrelevant" of what exists). Deciding "is this actually relevant, or should we tell the user we found nothing?" is explicitly **not** this method's job — that threshold/cutoff logic belongs to the calling layer, which is what Phase 6's `Retriever` (and Phase 9's fallback behavior) will add. Keeping `semantic_search` as a pure ranking utility, with no opinion about relevance cutoffs, keeps it simple and reusable for whatever the caller needs it for.

## How it was tested

```python
from bootstrap import build_knowledge_base
from embeddings_client import EmbeddingsClient

facts, procedures = build_knowledge_base()
all_entries = facts.all_entries() + procedures.all_entries()

client = EmbeddingsClient()
results = client.semantic_search(
    "How do I know when my chicken is safely cooked?", all_entries, top_k=3
)
for r in results:
    print(f"{r['score']:.3f}  {r['id']}  {r['text'][:70]!r}")
```

Output:

```
0.725  fact-001       'Chicken and other poultry are safely cooked when their internal temper'
0.694  roast_chicken#1 'Roast Chicken - Steps\n1. Preheat the oven to 220°C (425°F). 2. Pat the'
0.650  fact-003       'Fish is safely cooked at an internal temperature of 63°C (145°F), or w'
```

This is exactly the ranking you'd want:

- **`fact-001`** (the chicken safe-temperature fact) is the strongest match, as expected — it's a near-direct answer to the question.
- **`roast_chicken#1`** (the recipe's Steps section, which also mentions the 74°C/165°F target) comes second — related, and it happens to repeat the same fact in a cooking context.
- **`fact-003`** (fish, not chicken) trails behind — still about food safety and internal temperatures, so it's not wildly off-topic, but correctly ranked lower than anything actually about chicken.

The `roast_chicken#1` result is a good example of the search working on *meaning*, not just word overlap: that chunk's text is "Preheat the oven... thermometer... thickest part..." — it never says "safely cooked" — yet it still ranks second because it's about the same underlying topic as the question. A plain keyword search would have missed it.

## What's next

Phase 6 wraps this in a `Retriever` that merges both registries, applies a relevance threshold, and actually injects the results into the conversation's system prompt before each LLM call — the first time retrieval will influence what the assistant actually says.
