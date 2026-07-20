# Phase 6 — Retrieval-Based Context Injection (Dynamic System Prompt v2)

## Goal

Actually *use* semantic search: before answering each user message, look up what's relevant in the knowledge base and fold it into the system prompt, so the model's answer is grounded in the project's own facts and recipes rather than only its general training knowledge. This is the phase where retrieval finally affects what the assistant says.

## The three new pieces

### 1. `retriever.py` (new) — deciding what's relevant

```python
class Retriever:
    def __init__(self, embeddings_client, facts_registry, procedures_registry):
        ...

    def search(self, user_question, top_k=RETRIEVAL_TOP_K, min_score=MIN_SIMILARITY_THRESHOLD):
        entries = self.facts_registry.all_entries() + self.procedures_registry.all_entries()
        ranked = self.embeddings_client.semantic_search(user_question, entries, top_k=top_k)
        return [entry for entry in ranked if entry["score"] >= min_score]
```

`Retriever` is the "calling layer" that Phase 5's explainer said would own the relevance-threshold decision. It merges both registries into one pool, ranks them via `semantic_search`, and then drops anything scoring below `MIN_SIMILARITY_THRESHOLD` (`config.py`, currently `0.5`). This threshold matters: `semantic_search` always returns `top_k` results no matter what, even for a completely unrelated question — the `Retriever` is what turns "the 3 least-bad matches" into "actually nothing relevant was found" when every score is low. `RETRIEVAL_TOP_K` (3) and `MIN_SIMILARITY_THRESHOLD` (0.5) both live in `config.py` as tunable constants.

### 2. `conversation_context.py` — dynamic system prompt v2

`assemble_system_prompt` now takes `retrieved_entries`:

```python
def assemble_system_prompt(self, retrieved_entries=None):
    content = self.persona
    if retrieved_entries:
        knowledge_lines = "\n".join(f"- {e['text']}" for e in retrieved_entries)
        content += f"\n\n## Relevant knowledge for this question\n...\n{knowledge_lines}"
    return {"role": "system", "content": content}
```

If nothing relevant was found, the system prompt is just the persona, unchanged — there's nothing to add, and the persona already tells the model to be honest about gaps. The new `refresh_system_prompt(retrieved_entries)` method **replaces `self.messages[0]` in place**:

```python
def refresh_system_prompt(self, retrieved_entries):
    self.messages[0] = self.assemble_system_prompt(retrieved_entries)
```

This is the crux design decision of this phase. The retrieved knowledge is *never* appended as a new turn in the conversation history — only the single system message at index 0 is overwritten, every turn, with whatever is relevant to the *current* question. Two reasons this matters:

- **Correctness**: if last turn's retrieved chunks about roast chicken stuck around while this turn asks about knife skills, the model would see stale, irrelevant context mixed in with the new question.
- **Cost** (a preview of Phase 7/8): if retrieved context were appended rather than replaced, every turn would re-send all previously retrieved chunks *plus* new ones, growing the prompt — and the token bill — turn over turn, for no benefit.

### 3. `agent.py` and `main.py` — wiring it together

`Agent.__init__` now accepts an optional `retriever`. In `process_message`, before adding the user's message to history:

```python
if self.retriever:
    retrieved_entries = self.retriever.search(user_message)
    self.context.refresh_system_prompt(retrieved_entries)
```

`main.py` builds the `Retriever` once at startup, reusing the same `embeddings_client` that embedded the knowledge base (so questions are embedded with the exact same model as the KB entries — mixing embedding models would make the similarity comparison meaningless). `bootstrap.build_knowledge_base()` was updated to return that client alongside the two registries so it doesn't need to be constructed twice.

## How it was tested

First, without a live chat call (cheaper, since it skips Groq and just re-uses the already-built registries):

```python
ctx = ConversationContext()
# ... before any question: system prompt is just the persona

retrieved = retriever.search("How much dried herb do I use instead of fresh?")
# -> [{'id': 'fact-010', 'score': 0.780, ...}]

ctx.refresh_system_prompt(retrieved)
# -> system prompt now ends with:
#    ## Relevant knowledge for this question
#    - Fresh herbs can be substituted with dried herbs at a ratio of
#      1 tablespoon fresh to 1 teaspoon dried, since dried herbs are
#      more concentrated.

ctx.refresh_system_prompt([])
# -> system prompt drops the "Relevant knowledge" section entirely
print(len(ctx.get_history()))  # 1 - confirms replace-in-place, not append
```

This confirmed: correct retrieval (0.780 similarity for the herb-substitution fact), correct injection into the system prompt, correct removal when nothing is found, and — critically — that the conversation history stays at exactly 1 message no matter how many times the system prompt is refreshed, proving it replaces rather than accumulates.

Then a full live CLI run asking the same herb-substitution question, confirming the real chat path (Groq call, tool-calling machinery, everything from Phases 1-5) still works correctly with the retriever wired in.

## What's next

Phase 7 adds token usage tracking and cost estimation — a good moment to actually measure how much the retrieved context from this phase adds to each request's token count.
