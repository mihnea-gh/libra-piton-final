# Phase 8 — Context Recycling / Compression

## Goal

Without any limit, `ConversationContext.messages` grows forever — every turn appends more messages, and every one of those gets re-sent (and re-billed) on every subsequent API call, since the whole history is sent each time. This phase caps that growth by trimming the oldest turns once the conversation gets too big.

## Strategy: sliding-window truncation, not summarization

Two ways to "recycle" context when it gets too big:

1. **Summarization** — ask the LLM to compress older turns into a short summary, replacing them with that summary. Preserves the *gist* of old context, but costs an extra API call (more latency, more money), needs its own prompt to get the summary quality right, and adds a new failure mode (what if the summarization call itself fails?).
2. **Sliding-window truncation** (what this project uses) — just drop the oldest turns outright once the estimated size goes over budget. No extra API call, fully deterministic, and trivial to verify by hand (you can predict exactly which messages will be dropped just by counting).

The tradeoff: truncation permanently loses detail from older turns — if the user asked something 15 turns ago that becomes relevant again, that specific exchange is just gone. Summarization would preserve a compressed version of it. For this project, truncation's simplicity and zero added cost/failure-surface won out — summarization is a reasonable "if you want to go further" extension, not built here.

## Why "turns," not just individual messages

A single user question can produce *more than one* message in history: the user message, an assistant message requesting a tool call, one or more tool result messages, and finally the assistant's real reply. If trimming deleted messages one at a time from the front without understanding this structure, it could delete a tool-call request but leave its orphaned tool result behind (or vice versa) — that would send Groq a malformed conversation (a `role: "tool"` message with no matching tool call before it) and the API would likely reject it.

`_group_into_turns()` avoids this by walking `self.messages[1:]` (skipping the system message) and starting a new group every time it sees a `role: "user"` message, folding everything after it (tool calls, tool results, final reply) into that same group until the next user message:

```python
def _group_into_turns(self):
    turns = []
    for message in self.messages[1:]:
        if message["role"] == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns
```

Trimming then always removes `turns[0]` — the single oldest turn — as one atomic unit, however many messages it contains.

## `trim_if_needed()` — the actual trimming loop

```python
def trim_if_needed(self):
    while self._estimate_tokens(self.messages) > CONTEXT_TOKEN_LIMIT:
        turns = self._group_into_turns()
        if len(turns) <= 1:
            break
        oldest_turn_size = len(turns[0])
        del self.messages[1:1 + oldest_turn_size]
```

Called automatically at the end of every `add_message()`, so trimming happens continuously rather than needing to be remembered/invoked separately elsewhere. It loops (not just a single `if`) because one oldest turn might not be enough to get back under budget if several turns are individually small — it keeps dropping the new oldest turn until either the estimate is back under the limit, or only one turn is left (the safety floor: the most recent turn is never dropped, even if it alone exceeds the budget, since the user's current exchange has to stay intact for the conversation to make sense).

## Estimating size without an exact tokenizer

```python
CHARS_PER_TOKEN = 4  # rough rule of thumb for English text

def _estimate_tokens(self, messages):
    total_chars = sum(len(m.get("content") or "") for m in messages)
    return total_chars // CHARS_PER_TOKEN
```

This is deliberately approximate — 4 characters per token is a commonly cited rule of thumb for English, not an exact count. An exact count *does* exist (Phase 7's `usage.prompt_tokens`, returned by Groq after a call completes) but that's only known *after* the API call already happened, whereas trimming has to decide *before* sending the request whether it's too big. Some estimate is unavoidable at this point in the pipeline regardless of how precise it is; `.get("content") or ""` guards against messages that have no `content` at all (an assistant message that only carries `tool_calls`, for example).

## `CONTEXT_TOKEN_LIMIT` — a self-imposed budget, not the model's actual limit

```python
CONTEXT_TOKEN_LIMIT = 6000
```

`llama-3.3-70b-versatile`'s real context window on Groq is far larger (128k tokens) — this cap exists to keep per-request cost and latency bounded on purpose, not because the model would otherwise error out. It's a deliberately modest number so the mechanism is easy to observe/demonstrate in a short test conversation rather than requiring dozens of real turns before ever triggering.

## How it was tested

Two isolated tests (no live API calls needed, since this logic only touches local message-list bookkeeping):

1. **Basic trimming**: added 10 simulated turns (~750 estimated tokens each) to a fresh `ConversationContext`. Result: only the 3 most recent turns (7, 8, 9) survived, estimated size dropped to 4912 tokens (under the 6000 limit), the system message was untouched, and total message count matched exactly `1 (system) + 3 turns * 2 messages = 7`.
2. **Tool-call round integrity**: built a turn with the full 4-message shape (user → assistant-with-tool_calls → tool result → final assistant reply), added 8 more large turns after it, and confirmed after trimming that every remaining turn still starts with its `role: "user"` message — i.e. no turn got split or orphaned partway through a tool-calling round.

Also re-ran the live CLI to confirm normal conversations are completely unaffected by this change when they're nowhere near the token budget (which is the common case for a short chat session).

## What's next

Phase 9 hardens everything built so far against real failures: network errors, Groq API errors (bad key, rate limits), missing knowledge base files, and defines what the assistant does when it genuinely can't get an answer.
