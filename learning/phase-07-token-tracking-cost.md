# Phase 7 — Token Usage Tracking & Cost Estimation

## Goal

Every Groq API call has a real dollar cost. Track how many tokens each call actually used, accumulate that across the whole session, and turn it into an estimated running cost — visible to the user after every turn.

## Where the token counts come from

Groq's chat completions response (OpenAI-compatible format) includes a top-level `usage` object on every response:

```json
{
  "choices": [...],
  "usage": {
    "prompt_tokens": 412,
    "completion_tokens": 87,
    "total_tokens": 499
  }
}
```

`prompt_tokens` is everything sent *to* the model this call (system prompt + full conversation history + tool schemas); `completion_tokens` is what the model generated *back*. This is exactly why Phase 6's system-prompt-replacement design and the earlier "don't accumulate retrieved context" decision matter for cost — every token in the system prompt gets billed on every single call, every turn.

## `token_tracker.py` (new)

```python
class TokenUsageTracker:
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0

    def record(self, usage):
        if not usage:
            return
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.call_count += 1

    def estimated_cost_usd(self):
        pricing = GROQ_PRICING.get(GROQ_MODEL_NAME)
        if not pricing:
            return None
        input_cost = (self.prompt_tokens / 1_000_000) * pricing["input_per_million_tokens"]
        output_cost = (self.completion_tokens / 1_000_000) * pricing["output_per_million_tokens"]
        return input_cost + output_cost
```

A simple running accumulator: every call to `.record(usage)` adds that call's prompt/completion tokens to a session-wide total. `record(None)` (e.g. if a call somehow returned no usage data) is a safe no-op rather than an error, since token tracking should never be the thing that crashes a conversation.

`estimated_cost_usd()` converts the accumulated token counts to dollars using a hand-maintained pricing table, since the Groq API's response doesn't include pricing — only raw token counts. Groq bills separately (and differently) for input vs. output tokens, which is why the pricing table has two separate rates.

## `config.py` — the pricing table

```python
GROQ_PRICING = {
    "llama-3.3-70b-versatile": {
        "input_per_million_tokens": 0.59,
        "output_per_million_tokens": 0.79,
    }
}
```

This is a static, hand-entered table — it will go stale if Groq changes prices, which is noted directly in the comment above it (with a link to check current rates). This is a reasonable tradeoff for a project like this: there's no API endpoint that returns "current pricing," so *some* human has to look it up and hardcode it periodically. Keying the table by model name also means adding a second model later (Phase — not built here, but a natural extension) is just one more dict entry, not a code change.

## `agent.py` — recording every call

```python
self.token_tracker = token_tracker or TokenUsageTracker()
...
response = self.llm_client.generate_response(..., tools=...)
self.token_tracker.record(response.get("usage"))
...
if tool_calls:
    ...
    response = self.llm_client.generate_response(...)
    self.token_tracker.record(response.get("usage"))
```

Both `generate_response` call sites in `process_message` now record usage — the first call (which may or may not trigger a tool) and the second call (only made when a tool was actually used, to get the final answer after the tool result comes back). A single user turn can therefore contribute one or two calls' worth of tokens to the running total, depending on whether a tool was invoked.

## `main.py` — showing it to the user

```python
summary = agent.token_tracker.get_summary()
cost = summary["estimated_cost_usd"]
print(f"[session tokens — prompt: {summary['prompt_tokens']}, "
      f"completion: {summary['completion_tokens']}, "
      f"total: {summary['total_tokens']} | est. cost: {cost_str}]")
```

Printed after every response, so the running total is always visible — not just a final summary at exit, which would hide how cost grows turn by turn.

## How it was tested

Ran two turns in one session: a plain knowledge question ("What is a mother sauce?") followed by a question that triggers the `lucky_number` tool ("What's my lucky number if I was born 01011990?") — the second turn exercises *both* `generate_response` call sites (the initial tool-eligible call, then the follow-up call after the tool result comes back), confirming both places that call `record()` actually get hit and the totals keep accumulating correctly across turns rather than resetting.

## What's next

Phase 8 uses these same token counts as the trigger for context recycling: once the conversation history gets big enough, older turns get trimmed to keep requests (and their token cost) from growing without bound.
