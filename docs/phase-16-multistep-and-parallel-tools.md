# Phase 16 — Multi-step Tool Reasoning (4p) + Parallel Tool Execution (3p)

**Goal:** let the agent use a tool's *output* to decide its next tool call, and
run independent tools at the same time.

**Results:** a genuine 2-round chain working live (search → scale), a **2.65x**
speedup on parallel tools, and — found by testing — a whole class of API
failure now recovered instead of fatal.

---

## 1. Why one tool round isn't enough

The Phase 1-15 agent did exactly this:

```
ask model -> got tool calls? -> run them -> ask model once more -> answer
```

One round. That's fine for *"convert 350F to C"*, but consider:

> *"Look up the roast chicken ingredients, then scale them to 8 servings."*

The arguments to `scale_recipe` **are** the output of `search_knowledge_base`.
With a single round, the model must decide both calls before seeing any result
— so it can only guess the ingredients. And that's exactly what it did on the
first live attempt: both tools fired in round 1, with invented ingredients.

The fix is to loop:

```python
for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
    response = self._call_llm("llm_call", iteration=iteration, tools=...)
    tool_calls, message = self._extract_tool_calls(message)
    self.context.add_message(message)
    if not tool_calls:
        return message.get("content", "")        # model is ready to answer
    for result in self._handle_tool_calls(tool_calls):
        self.context.add_message(result)         # feed results back, loop again
```

Each pass appends the tool results to the conversation, so the *next* pass sees
them. That's the entire mechanism behind "agentic" behaviour: **the loop is the
agent.** Everything else is bookkeeping.

Verified live — the structured log shows two distinct rounds:

```
tool_round 1 -> ['search_knowledge_base']
tool_round 2 -> ['scale_recipe']
```

Round 2's arguments came from round 1's output. That's the feature.

## 2. Bounding the loop — where a runaway agent actually costs money

`for iteration in range(1, MAX_TOOL_ITERATIONS + 1)` rather than `while True`.

**Every round is a real API call.** A model that gets stuck requesting tools in
a cycle — calling `search_knowledge_base` over and over because it's not
satisfied with the results — would spend indefinitely and hang the CLI. This is
the single most important line in the phase, and it's a `range()`.

What happens when the budget runs out matters just as much. Returning an error
would throw away everything gathered. Instead:

```python
def _answer_without_tools(self, reason):
    ...
    response = self._call_llm("llm_final")     # note: no tools= argument
```

**Ask once more with the tools withheld.** The model physically cannot request
anything, so it has to answer in plain language from what it already has —
which is usually plenty. The canned `FALLBACK_TOOL_LOOP` message is only
reached if even that call fails.

Verified with a fake LLM scripted to request tools forever:

```
4. runaway -> stopped after 6 llm calls (limit=5)
   final call had tools withheld: True
```

Five tool rounds, then one tools-withheld call. Bounded, and still useful.

## 3. Parallel execution

Within a single round, the model chose all its tool calls **before seeing any
of their results**. That's not a coincidence of implementation — it's what a
round *is* — and it means those calls are independent by construction, so
running them simultaneously is always safe.

```python
if len(tool_calls) < 2 or not TOOL_PARALLEL_ENABLED:
    return [self._execute_tool_call(tc) for tc in tool_calls]

with ThreadPoolExecutor(max_workers=min(len(tool_calls), MAX_TOOL_WORKERS)) as pool:
    return list(pool.map(self._execute_tool_call, tool_calls))
```

**Why threads, given Python's GIL?** The GIL prevents threads from running
Python *computation* simultaneously — but tool time here is dominated by
*waiting*: `search_knowledge_base` blocks ~2.5s on an HTTP call to Ollama. A
thread waiting on I/O releases the GIL, so waiting overlaps perfectly. Threads
are the right tool for I/O-bound concurrency; they'd be pointless for
CPU-bound work.

**Why `pool.map` and not `as_completed`?** Because `map` returns results **in
input order**, and each tool message must line up with the `tool_call_id` it
answers. Getting results back in completion order would mismatch them.

**Why the `< 2` shortcut?** Spinning up a thread pool to run one function is
pure overhead — and one tool call is the common case.

Measured with three artificially slow (0.5s) tools:

```
3x500ms tools took 565 ms   (sequential would be ~1500 ms)   -> 2.65x
```

Order verified separately with tools of differing durations (0.3s, 0.05s,
0.15s), so they finish B, C, A:

```
3. order -> ['A', 'B', 'C']   (request order preserved)
```

Live: *"Convert 350F to celsius, 2 cups to ml, and 1 lb to grams"* →
`tool_execution: 3 calls` in one round → *"176.67 c, 473.18 ml, 453.59 g."*

### The concurrency bug this introduced (and fixed)

`PerformanceMetrics._record` is now called from several threads at once, and it
does read-modify-write on a shared dict:

```python
stat["count"] += 1
```

That is **not atomic**. Two threads finishing together can both read `count=4`
and both write `5` — silently losing a measurement. Fixed with a lock:

```python
self._lock = threading.Lock()
...
def _record(self, stage, duration_ms, failed):
    with self._lock:
        ...
```

Worth internalizing: **the moment you add threads, every shared mutable
accumulator becomes suspect.** Here the damage would have been a wrong number
in a stats table; in other code it's a corrupted balance.

## 4. Hardening `_execute_tool_call`

Splitting one call's execution into its own method (so it could be handed to
the pool) was also the moment to make it total — it now **never raises**, and
turns every failure into a tool result the model can read and react to:

| Failure | Result fed back to the model |
|---|---|
| Unknown tool | `Tool 'x' not found` |
| Arguments aren't valid JSON | `Tool 'x' was called with invalid JSON arguments: ...` |
| Wrong/invented argument names (`TypeError`) | `Tool 'x' was called incorrectly: ...` |
| Tool raised anything else | `Tool 'x' failed: ...` |

All four verified. The reason to distinguish them is that they suggest
*different corrections*: "not found" means pick another tool, "called
incorrectly" means re-read the schema and retry. An exception escaping here
would instead kill the entire turn over one bad call.

## 5. The big find: Groq rejecting the model's own tool calls

The multi-step live test failed three times in a row with the generic fallback
message. The log said only:

```
LLM call failed: Groq API request failed: 400 Client Error: Bad Request
```

**"400 Bad Request" with no detail is a useless error**, so the first fix was
to stop discarding the response body:

```python
raise LLMUnavailableError(
    f"Groq API request failed: {exc}. Response: {response.text[:500]}"
)
```

Which immediately revealed the actual cause:

```json
{"error":{"message":"tool call validation failed: parameters for tool
 search_knowledge_base did not match schema: errors:
 [`/max_results`: expected integer, but got string]",
 "code":"tool_use_failed",
 "failed_generation":"<function=search_knowledge_base>{\"query\": \"Roast Chicken - Ingredients\", \"max_results\": \"1\"}</function>"}}
```

The model wrote `"max_results": "1"` — a **string** where the schema declares an
integer — and Groq validated it server-side and refused. A one-character
mistake (a pair of quotes) was killing the entire turn.

### The recovery, and why it was nearly free

Look closely at `failed_generation`. It's in the format
`<function=name>{json}</function>` — **exactly the leaked-call format Phase 15
already built a parser for.** So the fix is mostly plumbing:

1. `ToolCallValidationError` ([errors.py](../errors.py)) carries
   `failed_generation`. It subclasses `LLMUnavailableError`, so any caller that
   doesn't know about this specific case still handles it safely as "the LLM
   call failed" — a new exception type can never escape uncaught.
2. `LLMClient._raise_bad_request` inspects the 400 body and raises the specific
   error when `code == "tool_use_failed"`.
3. The agent catches it and feeds `failed_generation` into the *existing*
   `_extract_tool_calls`, which recovers the call and continues the round.

Phase 15's parser was written for a different problem (text-leaked calls) and
handled this one unchanged. That's the payoff for having written it as a
standalone module with a narrow contract rather than inline in `Agent`.

If recovery *doesn't* work (the call names a nonexistent tool, say), an
explicit flag routes it to `_answer_without_tools` — because that raw text is
API error debris, not an answer, and must never be shown to the user or added
to the conversation. Verified: `raw debris NOT in history: True`.

Live result — the same request that failed 3/3 before now completes, recovering
**two** rejected calls mid-chain:

```
WARNING: Recovering a tool call the API rejected: ... `/from_servings`: expected integer, but got string
tool_round 1 -> ['search_knowledge_base']
tool_round 2 -> ['scale_recipe']
AI: Here's the ingredients list for roast chicken, scaled for 8 servings: ...
```

## 6. A knowledge base bug, found by the feature working

With the chain finally running, the answer was *wrong*:

> *"you'll need 8 whole chickens (about 14.4 kg)"* — for 8 servings.

The tools worked perfectly. The model had called `scale_recipe` with
`from_servings=1`, so it scaled ×8 instead of ×2. Why? Because
`roast_chicken.md` **never said how many servings it makes**. The model had to
guess, and guessed wrong.

This is not a code bug. It's a *data* bug, and the fix is one line in the
knowledge base:

```markdown
## Ingredients

Serves 4.
```

Re-running:

```
- 2 whole chickens (about 3.6 kg / 8 lb)
- 4 tablespoons olive oil
- 2 lemons, halved
- 8 garlic cloves, smashed
```

Correct. Two things to take from this:

1. **Garbage in, garbage out applies to knowledge bases.** No amount of
   agent sophistication invents a fact the corpus doesn't contain. When an
   agent reasons well but answers wrong, suspect the data.
2. The startup banner read `25 from cache, 1 newly computed` — the Phase 11
   content-addressed cache re-embedded **only the chunk I edited**, exactly as
   designed, with no invalidation logic anywhere.

(`mother_sauces.md` and `knife_skills.md` were checked too — they carry no
quantities at all, so serving counts don't apply.)

## 7. How it was verified

Mechanics were tested against a **fake LLM** — a scripted stand-in with no
network. This matters: I could force a runaway loop, a dead API, and malformed
tool calls on demand, deterministically and for free. Live testing can't
reliably produce those.

| Test | Result |
|---|---|
| 3 sequential tool rounds chain correctly | ✅ 3 LLM calls |
| 3×500ms tools run in parallel | ✅ 565ms (2.65x) |
| Result order preserved despite finish order | ✅ A, B, C |
| Runaway loop stopped at limit | ✅ 5 rounds + tools-withheld call |
| Tool raises | ✅ reported to model, turn continues |
| Unknown tool | ✅ |
| Invented argument name | ✅ |
| Malformed JSON arguments | ✅ |
| LLM dies mid-loop | ✅ persona fallback, history stays coherent |
| Rejected tool call recovered | ✅ |
| Unrecoverable rejection | ✅ answers without tools, no debris shown |

Live: the search→scale chain, and 3 parallel conversions in one round.

## 8. What you can play with

- Set `MAX_TOOL_ITERATIONS = 1` in `config.py` to feel the old behaviour —
  chained questions become unanswerable.
- Set `TOOL_PARALLEL_ENABLED = False` and compare `/stats` on a
  three-conversion question.
- `grep tool_round logs/agent.jsonl` to see how many rounds your questions
  actually take. Most take one.

## What's next

Phase 17: **Chunk Overlap + Retrieval Threshold Tuning**. The chunker currently
splits on headings with no overlap, and `MIN_SIMILARITY_THRESHOLD = 0.5` was
picked by intuition rather than measurement. The final phase adds configurable
overlap and an evaluation script that tunes that threshold with evidence —
closing the loop on the same "measure, don't guess" theme as Phase 12.
