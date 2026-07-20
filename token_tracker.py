"""
Token usage tracking and cost estimation.

Groq's chat completions responses include a "usage" object with
prompt_tokens / completion_tokens / total_tokens for that single call.
This module accumulates those across every call made during a session
and turns the running totals into an estimated dollar cost using a
static, hand-maintained pricing table (Groq doesn't return pricing in
its response, so there's no way to compute cost without one).
"""

from config import GROQ_MODEL_NAME, GROQ_PRICING


class TokenUsageTracker:
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0

    def record(self, usage):
        """Accumulate one API call's token usage.

        `usage` is the "usage" dict Groq returns with every chat
        completion response. Safe to call with None/{} (e.g. a failed
        call that never got a response) - it's just a no-op.
        """
        if not usage:
            return

        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.call_count += 1

    def restore(self, summary):
        """Re-seed the counters from a previously saved summary.

        Resuming a session should resume its running cost too - otherwise
        a long conversation would appear to cost nothing simply because it
        was reopened. Accepts the exact dict get_summary() produces, so
        save and restore stay symmetric.
        """
        if not summary:
            return

        self.prompt_tokens = summary.get("prompt_tokens", 0)
        self.completion_tokens = summary.get("completion_tokens", 0)
        self.call_count = summary.get("calls", 0)

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    def estimated_cost_usd(self):
        """Estimate cumulative cost in USD, or None if no pricing is known."""
        pricing = GROQ_PRICING.get(GROQ_MODEL_NAME)
        if not pricing:
            return None

        input_cost = (self.prompt_tokens / 1_000_000) * pricing["input_per_million_tokens"]
        output_cost = (self.completion_tokens / 1_000_000) * pricing["output_per_million_tokens"]
        return input_cost + output_cost

    def get_summary(self):
        return {
            "calls": self.call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd(),
        }
