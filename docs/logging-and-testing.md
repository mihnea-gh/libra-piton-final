# Packaging, Secrets, Conversation Logging, and Tests

Not a numbered phase — this covers the work needed to make the project
**clonable and runnable by someone else from the documentation alone**, plus
the first automated tests.

Four things: a real README, the API key moved out of the repository, logging
of the actual conversation content, and a test suite.

---

## 1. The security problem found first

Before any of the planned work, a check of what was about to be committed
found this:

```
commit 0f21726 "mesaj"  →  HEAD -> master, origin/master
```

That commit was **already pushed to GitHub**, and it contained `config.py`
with a live Groq API key in plain text.

Earlier phases had treated this as a deliberate simplification — the comment
in `config.py` literally said *"a real secret sitting in plain text by design…
don't commit this file"*. That comment was doing no work at all: `config.py`
is tracked by git, and `git add .` doesn't read comments.

### Why this is worse than it looks

- **Public repositories are scanned by bots** within minutes of a push.
  Leaked keys get used, usually to run someone else's workload on your quota.
- **Deleting the key in a later commit does not remove it.** Git keeps every
  version; `git show 0f21726:config.py` still prints it. The only true fixes
  are revoking the key or rewriting history.

The key was revoked and replaced. **Rotation is the real fix** — once a secret
has been pushed, it must be treated as compromised no matter what you do to
the repository afterwards.

### The fix

```python
# config.py
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
```

An environment variable lives **outside** the repository, so it cannot be
committed by accident. That's the entire point — not that env vars are
magically secure, but that they aren't in a file `git add .` will pick up.

A missing key is then caught at startup rather than at the first API call:

```python
def check_api_key():
    if GROQ_API_KEY:
        return True
    print(MISSING_API_KEY_MESSAGE)
    return False
```

Both entry points call it first thing. Without this, a colleague who skipped
the setup step would wait ~100 seconds for the knowledge base to embed, ask a
question, and get an opaque HTTP 401. **Fail early, and say what to do.**

`.gitignore` also gained `.env`, `.env.*`, `secrets.py`, and
`local_config.py` — none of which the project uses, but which are where a
person is most likely to put a key out of habit.

---

## 2. `requirements.txt` — and why not `pip freeze`

The obvious command is:

```bash
pip freeze > requirements.txt
```

Don't. `pip freeze` lists **every package installed in your environment**,
not the ones this project uses. On a machine without a virtual environment
that's dozens of unrelated packages. The result is a file that installs slowly,
can fail on another OS, and tells the reader nothing about what actually
matters.

Instead the dependency list was derived from the source, by parsing every file
with `ast` and collecting every import that is neither standard library nor
local:

```
Third-party imports found:
  requests     used in: embeddings_client.py, llm_client.py
```

**One.** Everything else — `json`, `os`, `re`, `logging`, `threading`,
`hashlib`, `http.server`, `concurrent.futures`, `fractions`, `datetime` — is
in the standard library. So:

```
requests>=2.31
pytest>=8.0
pytest-cov>=5.0
```

`>=` rather than `==` because this project uses no version-sensitive APIs, so
pinning would force a colleague to downgrade packages for no reason.

---

## 3. Logging the conversation itself

The project already had strong logging from
[phase 12](phase-12-logging-and-metrics.md): an app-level logger, JSON Lines
to a file, plain text to the console, per-stage timings, and errors everywhere.

But it was logging *machinery*, not *content*. You could see that retrieval
returned 3 chunks in 4,443 ms — and not what the user asked or what the
assistant replied. Four events were added:

| Event | Level | Content |
|---|---|---|
| `user_message` | INFO | the question, logged **before** anything is done with it |
| `tool_call` | INFO | tool name **and its arguments** |
| `tool_result` | INFO | what the tool returned |
| `assistant_message` | INFO | the answer the user actually saw |

`user_message` is logged first thing on entry, deliberately: if the turn
explodes three steps later, the log still shows what was asked.

`tool_result` truncates the human-readable line at 200 characters (a retrieved
recipe chunk is long) while the structured field keeps the full text — the
console stays readable, the file stays complete.

### The bug this immediately exposed

The first live verification produced:

```
[INFO] user_message   user question: Convert 2 cups to ml. Be brief.
[INFO] tool_call      convert_units(from_unit='cup', to_unit='ml', value=2)
[INFO] tool_result    2 cup = 473.18 ml
```

No `assistant_message`. The turn had hit a Groq rate limit on the second
round, returned the fallback message, and **the answer was never logged** —
because I had put the logging next to the successful `return` inside the loop,
and the failure path returns from somewhere else entirely.

A log containing a question with no answer is precisely the log you cannot
debug from.

The fix was to move it to the single exit point of the turn:

```python
def process_message(self, user_message):
    with self.metrics.measure("turn_total"):
        answer = self._process_message(user_message)

    logger.info("assistant answer: %s", answer,
                extra={"event": "assistant_message", "text": answer})
    return answer
```

Now *every* path — a normal answer, a rate-limit fallback, an exhausted tool
budget, an unreachable API — passes through that one line.

**The general lesson: when something must happen on every path, put it on the
path they all share.** This is the same reasoning that made `turn_total` wrap
`_process_message` rather than being started and stopped at each return.

Verified afterwards by scripting a fake LLM that succeeds at a tool call and
then rate-limits:

```
[INFO ] user_message       user question: Convert 2 cups to ml
[INFO ] tool_call          convert_units(value=2, from_unit='cup', to_unit='ml')
[INFO ] tool_result        convert_units -> 2 cup = 473.18 ml
[ERROR] llm_unavailable    LLM rate limited: limit
[INFO ] assistant_message  assistant answer: Phew - I've been cooking a bit too fast...
```

All four events present, including on the failure path.

---

## 4. Tests

### Why `cosine_similarity` is the right thing to test first

```python
def cosine_similarity(self, vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = sum(a ** 2 for a in vec1) ** 0.5
    magnitude2 = sum(b ** 2 for b in vec2) ** 0.5
    return dot_product / (magnitude1 * magnitude2)
```

It is a **pure function**: no network, no files, no state, no randomness. Same
inputs, same output, forever. That makes it trivially testable — and it is
also the single most important calculation in the project, since every
retrieval decision reduces to its result.

Compare with `get_embedding`, which needs Ollama running, or
`process_message`, which needs Groq. Those require mocking to test. Pure
functions require nothing. **When you're deciding what to test first, look for
the pure functions — best value per unit of effort.**

### The three required scenarios, and what they mean geometrically

Cosine similarity measures the **angle** between two vectors, ignoring length:

```
    cos(θ) = (A · B) / (|A| × |B|)
```

| Scenario | Angle | Result |
|---|---|---|
| Identical vectors | 0° | `1.0` |
| Different vectors | somewhere between | strictly between `0` and `1` |
| Orthogonal (perpendicular) | 90° | `0.0` |
| Opposite | 180° | `-1.0` |

```python
def test_orthogonal_vectors_return_zero(client):
    assert client.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
```

### Why `pytest.approx` and not `==`

Floating-point arithmetic is not exact. `0.1 + 0.2 == 0.3` is `False` in
Python, as in almost every language. A similarity computed through three
square roots and a division can land at `0.9999999999999998` rather than
`1.0`. `pytest.approx` compares within a small tolerance, which is the
correct way to assert on floats.

### Beyond the three required cases

Seven more tests cover properties that would be silently wrong otherwise:

| Test | Catches |
|---|---|
| Scale invariance | Failing to divide by the magnitudes — a long document would outrank a relevant short one purely for being long. |
| Symmetry | Argument order accidentally mattering. |
| Negative components | Wrongly taking absolute values. Real embeddings are full of negatives; a test using only positive numbers would never notice. |
| Range `[-1, 1]` | Any result outside the mathematically possible range. |
| 1024 dimensions | Anything that only works on toy 2-D input. Also confirms near-identical vectors score >0.99, which the `0.5` threshold depends on. |
| Hand-calculated value | The test merely mirroring the implementation. `[3,4]·[4,3] = 24/25 = 0.96`, worked out on paper. |

That last one matters more than it looks. A test written by reading the code
can encode the same misunderstanding the code has. Computing one case
independently is the only way to check the *formula*, not just the
transcription.

### The fixture, and why the cache is disabled

```python
@pytest.fixture
def client():
    return EmbeddingsClient(cache=EmbeddingCache(path="unused", enabled=False))
```

Constructing a client normally opens the on-disk cache file. `cosine_similarity`
never touches it, but the constructor would. **A unit test that touches the
filesystem can fail for reasons unrelated to what it tests** — a missing
directory, a permissions problem, a corrupted cache. Disabling it keeps the
test honest.

This is exactly what the injectable `cache` parameter added in
[phase 11](phase-11-embedding-cache.md) was for. Dependency injection isn't
ceremony; it's what makes a class testable in isolation.

### Coverage

```bash
py -m pytest --cov=embeddings_client --cov-report=term-missing
```

```
Name                   Stmts   Miss  Cover   Missing
embeddings_client.py      36     21    42%   34-70, 108-120
```

42% for the **file** — but the requirement is 100% for the **method**. The
uncovered lines are `get_embedding` (HTTP to Ollama) and `semantic_search`,
neither of which is in scope.

Measured precisely by parsing the file with `ast` to find the method's line
range and cross-referencing coverage's JSON report:

```
cosine_similarity spans lines 72-91
  executed : [72, 88, 89, 90, 91]
  missing  : NONE
  coverage of cosine_similarity: 5/5 = 100%
```

Worth understanding *why* 100% is easy here: the method has **no branches** —
no `if`, no loop over alternatives, just four sequential statements. Line
coverage and branch coverage are identical for straight-line code, so a single
test technically achieves 100%. The other nine exist because **coverage is not
correctness**: it tells you a line ran, not that it produced the right answer.
A test asserting `similarity == 42` would also report 100%.

### A known edge case, left deliberately

A zero vector makes `magnitude1 * magnitude2` zero, so the final division
raises `ZeroDivisionError`. It is reachable in principle (embedding an empty
string). The behaviour was left as-is by choice: the guard would be one line,
but it changes behaviour, and an unreachable-in-practice crash that is
*documented* is better than a silent `0.0` that hides a broken embedding.

Noting it here is the point — a known limitation written down is a decision;
the same limitation undiscovered is a bug.

### Running

```bash
py -m pytest              # 10 passed in 0.17s
```

Use `py -m pytest`, not bare `pytest`: pip installs `pytest.exe` into a
`Scripts` directory that is frequently not on `PATH` on Windows, which is
exactly what happened here. `py -m pytest` always works.

---

## 5. README

Rewritten from scratch — the previous one described the Phase-10 project and
predated sessions, the extra tools, the web UI, and everything after.

The bar was explicit: **a colleague must be able to clone and run this using
the repository's documentation alone.** So the claims were verified rather
than assumed:

- every local link resolves (5/5)
- the "Project structure" section matches the filesystem exactly — nothing
  undocumented, nothing listed that doesn't exist (checked by script)
- `py -m pytest` produces the 10 passing tests it claims
- `requirements.txt` is complete, verified by AST-scanning every import
- no real key remains in any tracked file — only `gsk_your_key_here`
  placeholders

Documentation that hasn't been executed is a hypothesis. These were checked.

---

## What you can play with

- Unset `GROQ_API_KEY` and run `py main.py` — see the early, actionable failure.
- Break a test on purpose (change `0.96` to `0.97`) and watch pytest's diff.
- `py -m pytest --cov=. --cov-report=term` for the whole project's coverage —
  it's low, and the reason is instructive: most of this codebase talks to the
  network, and testing that properly needs mocks.
- After a conversation, read `logs/agent.jsonl` and reconstruct the turn from
  `user_message` → `retrieval` → `tool_call` → `tool_result` →
  `assistant_message`.
