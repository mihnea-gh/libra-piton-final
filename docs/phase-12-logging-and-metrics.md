# Phase 12 — Structured Logging + Performance Metrics (4p)

**Goal:** make "what is this program doing, and where is the time going?" a
built-in property of the system instead of something you bolt on with a
throwaway `time.perf_counter()` script.

**Headline finding:** it turns out **retrieval, not the LLM, is the slowest
part of a turn** — 4,443ms average vs 1,415ms for the Groq call. I would not
have guessed that, which is precisely the argument for measuring.

---

## 1. Why "structured" logging?

The project already used `logging` — `logger.warning("Could not load facts
from %s: %s", ...)`. That's fine for a human reading a terminal. But try
answering these questions from those logs:

- *"What was the average retrieval time over my last 50 questions?"*
- *"Which knowledge base chunks get retrieved most often?"*
- *"How many turns hit the fallback path?"*

With prose log lines, you're writing regexes against sentences that were
never designed to be parsed. Change the wording of a message and your regex
silently breaks.

Structured logging flips this: every log line is a **JSON object with named
fields**.

```json
{"timestamp": "2026-07-20T22:26:45", "level": "INFO", "logger": "agent",
 "message": "retrieved 3 entries", "event": "retrieval", "result_count": 3,
 "top_ids": ["roast_chicken#1", "roast_chicken#2", "roast_chicken#0"],
 "top_scores": [0.759, 0.695, 0.681]}
```

Now "average retrieval time" is `avg(duration_ms) where stage='retrieval'` —
a field lookup, not text mining. The human-readable `message` is still there;
it's just no longer the *only* thing there.

### Why JSON Lines (one object per line) and not one big JSON array?

A `.jsonl` file stays **appendable and streamable** exactly like a plain text
log: you can `tail -f` it, and each line parses independently. A single JSON
array would need the closing `]` rewritten on every append, and couldn't be
parsed at all until the program exited. This is why JSON Lines is the de facto
standard for machine-readable logs.

## 2. The implementation

New file: [`observability.py`](../observability.py).

### `JsonLinesFormatter`

Python's `logging` lets you attach arbitrary data to a record via
`extra={...}`. The formatter's job is to find those fields and promote them to
top-level JSON keys:

```python
for key, value in record.__dict__.items():
    if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
        payload[key] = value
```

`_STANDARD_RECORD_ATTRS` is the set of attributes Python puts on *every*
`LogRecord` (`levelname`, `pathname`, `lineno`, ...). Anything **not** in that
set was put there by my `extra={...}`, so that set-difference is how the
formatter distinguishes "framework noise" from "the fields I actually care
about" — no configuration or field whitelist needed.

One defensive detail:

```python
return json.dumps(payload, default=str)
```

`default=str` means an unexpected non-serializable object in `extra` gets
stringified instead of raising. **A logger must never crash the code it was
added to observe.** That principle shows up three times in this phase.

### Two handlers, two levels

```python
console.setLevel(LOG_CONSOLE_LEVEL)     # "WARNING" - readable text
file_handler.setLevel(LOG_FILE_LEVEL)   # "INFO"    - JSON lines
```

This is the whole trick to logging that doesn't annoy you: the **console stays
quiet** (only warnings and errors interrupt the conversation), while the
**file records everything** for later. Two audiences, two formats, two
thresholds, one `logger.info()` call at the call site.

Set `LOG_CONSOLE_LEVEL = "INFO"` in `config.py` if you want to watch every
stage fire live — useful while learning, noisy in normal use.

Two more small robustness points in `setup_logging()`:

```python
root.handlers.clear()   # idempotent: calling setup twice won't double every line
```

```python
try:
    file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
except OSError as exc:
    root.warning("Could not open log file %s: %s", LOG_FILE_PATH, exc)
    return          # keep running with console logging only
```

An unwritable log file degrades to console-only rather than killing startup.

### `PerformanceMetrics` — timing as a context manager

```python
@contextmanager
def measure(self, stage, **fields):
    start = time.perf_counter()
    failed = False
    try:
        yield
    except Exception:
        failed = True
        raise
    finally:
        duration_ms = (time.perf_counter() - start) * 1000
        self._record(stage, duration_ms, failed)
        logger.info(..., extra={"event": "stage_completed", "stage": stage, ...})
```

Three deliberate choices:

**Why a context manager?** Because a stage physically cannot be left unclosed.
With manual `start = ...` / `end = ...` calls, an early `return` or a raised
exception in between skips the "stop the clock" line and your measurement
silently vanishes.

**Why `finally`?** So a stage that *fails* is still timed. A call that failed
after 30 seconds is the single most interesting measurement in the whole file
— that's the one you're debugging. Note it re-`raise`s: measuring must never
change behavior.

**Why `time.perf_counter()` and not `time.time()`?** `time.time()` is wall
clock time, which can jump backwards (NTP correction, DST). `perf_counter` is
a monotonic high-resolution counter meant exactly for measuring durations.

`**fields` is what lets a timing carry context: `measure("tool_execution",
tool_name=tool_name)` puts the tool's name right into the emitted event, so
you can later ask "which tool is slow?" rather than just "tools are slow."

### What gets reported

`get_summary()` returns `count / failures / avg_ms / min_ms / max_ms /
total_ms` per stage. **Averages alone lie** — one 8-second outlier among
twenty fast calls barely moves an average but jumps out as a `max`. So both
are reported.

## 3. Instrumenting the app

**[`agent.py`](../agent.py)** — four stages now timed: `turn_total`,
`retrieval`, `llm_initial`, `llm_followup`, plus `tool_execution` per tool.

> **Superseded.** Phase 16 replaced the fixed "initial call + follow-up call"
> pair with a bounded loop, so both became a single `llm_call` stage carrying
> an `iteration` field. The stage names in the tables below are what this
> phase produced; current output shows `llm_call` instead.
>
> Four content events — `user_message`, `assistant_message`, `tool_call`,
> `tool_result` — were added later still (see
> [logging-and-testing](logging-and-testing.md)), so they don't appear in this
> phase's examples either.

While adding this I noticed the two LLM call sites had drifted into
near-duplicates (each doing "call, record tokens, ..."), and adding timing to
both would have tripled the duplication. So they were folded into one helper:

```python
def _call_llm(self, stage, **kwargs):
    with self.metrics.measure(stage):
        response = self.llm_client.generate_response(self.context.get_history(), **kwargs)
    usage = response.get("usage") or {}
    self.token_tracker.record(usage)
    logger.info("llm call complete (%s)", stage, extra={"event": "llm_call", ...})
    return response
```

Now token bookkeeping, timing, and logging can't drift apart between the
initial call and the post-tool follow-up. **This is a good habit to notice:
adding cross-cutting concerns like logging tends to expose duplication,
because you feel the pain of writing it twice.**

`process_message` was split into a thin timed wrapper plus the real work:

```python
def process_message(self, user_message):
    with self.metrics.measure("turn_total"):
        return self._process_message(user_message)
```

This keeps the `turn_total` measurement honest — it wraps *everything*,
including the early-return fallback paths, without having to remember to time
each exit point.

Retrieval now logs which chunks won and by how much:

```python
extra={"event": "retrieval", "result_count": ..., "top_ids": [...], "top_scores": [...]}
```

Deliberately ids and scores, **not the chunk text** — enough to reconstruct
*why the agent answered the way it did* after the fact, without bloating every
log line with kilobytes of recipe.

**[`bootstrap.py`](../bootstrap.py)** — `build_knowledge_base(metrics=None)`
now times itself and logs cache hits/misses as fields. The 103s-vs-0.036s
measurement from Phase 11, which needed a throwaway script, is now recorded
automatically on every run.

**[`main.py`](../main.py)** — calls `setup_logging()` first thing (nothing
logged before that goes anywhere useful), creates **one** `PerformanceMetrics`
shared by bootstrap and the agent, adds a `stats` command, and prints the
summary on exit.

**[`config.py`](../config.py)** — `LOGGING_ENABLED`, `LOG_CONSOLE_LEVEL`,
`LOG_FILE_LEVEL`, `LOG_FILE_PATH`. **[`.gitignore`](../.gitignore)** — `logs/`
added (runtime output, not source).

## 4. The results — and what they revealed

A live two-turn session (real Groq calls, one of which triggered a tool):

```
stage                  calls    avg ms    min ms    max ms
----------------------------------------------------------
knowledge_base_build       1       4.2       4.2       4.2
llm_followup               1    1177.2    1177.2    1177.2
llm_initial                2    1415.6     873.6    1957.6
retrieval                  2    4443.2    3281.6    5604.7
tool_execution             1       0.6       0.6       0.6
turn_total                 2    6454.8    5246.0    7663.5
```

**Retrieval is ~3x slower than the LLM call.** That is genuinely surprising —
the mental model is "the big cloud model is the expensive part." So I drilled
into it:

| Operation | Time |
|---|---|
| Embedding the question via Ollama (cache miss) | **6,260 ms** |
| Same question again (cache hit) | 76 ms |
| Pure cosine ranking over 26 entries | ~69 ms |

The math is *not* the problem — ranking 26 entries takes 69ms. **~99% of
retrieval time is the single Ollama call to embed the user's question.**
`bge-m3` running on CPU is simply slow per call.

Three things follow from this, and none of them were guesses:

1. Phase 11's cache pays off far more than expected — it removes a
   6-second operation, not a trivial one.
2. Any future "make it faster" work should target the embedding call
   (a smaller embedding model, or GPU), **not** the ranking loop. Without
   this measurement, optimizing the cosine loop would have been the
   intuitive-but-useless move.
3. `knowledge_base_build` at 4.2ms confirms the Phase 11 cache is working
   end-to-end in the real app, not just in a test script.

This is the entire point of metrics: **it replaced my intuition with a number,
and my intuition was wrong.**

## 5. A bug the output caught

The first summary printed misaligned:

```
knowledge_base_build     1       4.2
llm_followup           1    1177.2
```

`knowledge_base_build` is 20 characters; the column was hardcoded to `<18`.
Fixed by deriving the width from the data:

```python
width = max(len("stage"), *(len(stage) for stage in summary)) + 2
```

Small, but it's the difference between a table that breaks the first time
someone adds a longer stage name and one that can't.

## 6. How it was verified

- **Live end-to-end run** against real Groq + Ollama: two turns, one of them
  invoking the `lucky_number` tool. 16 structured log lines written, all
  valid JSON, all carrying their `event`/`stage`/`duration_ms` fields.
- **Failure path**: deliberately raised inside a `measure()` block —
  confirmed the exception still propagates, the duration is still recorded,
  and `failures: 1` shows up in the summary.
- **Alignment fix** re-verified with a 20-character stage name.

## 7. What you can play with

- Open `logs/agent.jsonl` after a session — every turn is fully reconstructable.
- Type `stats` mid-conversation for a live timing table.
- Set `LOG_CONSOLE_LEVEL = "INFO"` in `config.py` to watch each stage fire.
- Try: `py -c "import json;[print(json.loads(l).get('stage'), json.loads(l).get('duration_ms')) for l in open('logs/agent.jsonl') if 'duration_ms' in l]"`
  — that one-liner is only possible *because* the logs are structured.

## What's next

Phase 13: **Sessions + Export/Import**. Right now closing the program throws
the entire conversation away. Next up: persisting conversations to disk,
supporting several named ones, and being able to export/import them as JSON.
